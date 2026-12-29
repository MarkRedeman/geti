# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LibreYOLO engine implementation."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import yaml
from torchvision import tv_tensors

from getitune.backend.libreyolo.callbacks import GetiMetricsCallback
from getitune.backend.libreyolo.data.materializer import materialize_dataset
from getitune.backend.libreyolo.tools.configurator import Configurator
from getitune.data.entity.base import ImageInfo
from getitune.data.entity.sample import Prediction, SampleBatch
from getitune.data.module import DataModule
from getitune.engine.engine import Engine
from getitune.types.device import DeviceType
from getitune.types.export import ExportFormat
from getitune.types.precision import Precision
from getitune.utils.device import is_xpu_available

from .models.base import LibreYOLOModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.utils.data import DataLoader
    from torchmetrics import Metric, MetricCollection

    from getitune.types import PathLike
    from getitune.types.label import LabelInfo
    from getitune.types.types import ANNOTATIONS, DATA, METRICS, MODEL

logger = logging.getLogger(__name__)


def _make_image_info(img_idx: int, shape: tuple[int, int]) -> ImageInfo:
    """Construct an ImageInfo without triggering Tensor overload resolution."""
    wrap = object.__getattribute__(ImageInfo, "_wrap").__get__(None, ImageInfo)
    return cast("ImageInfo", wrap(torch.empty(0), img_idx=img_idx, img_shape=shape, ori_shape=shape))


def _make_bboxes(boxes: torch.Tensor, canvas_size: tuple[int, int]) -> tv_tensors.BoundingBoxes:
    """Construct BoundingBoxes without triggering Tensor overload resolution."""
    wrap = object.__getattribute__(tv_tensors.BoundingBoxes, "_wrap").__get__(None, tv_tensors.BoundingBoxes)
    return cast("tv_tensors.BoundingBoxes", wrap(boxes, format="XYXY", canvas_size=canvas_size))


@dataclass
class _TaskPrediction:
    """Single-image prediction produced by the LibreYOLO model."""

    boxes: torch.Tensor | None = None
    scores: torch.Tensor | None = None
    labels: torch.Tensor | None = None
    probs: torch.Tensor | None = None
    masks: torch.Tensor | None = None
    logits: torch.Tensor | None = None


class LibreYOLOEngine(Engine):
    """Engine backed by the ``libreyolo`` library."""

    _EXPORTED_MODEL_BASE_NAME: ClassVar[str] = "exported_model"
    _LAST_TRAIN_CHECKPOINT_FILE: ClassVar[str] = ".last_train_checkpoint"
    backend_name: ClassVar[str] = "libreyolo"
    model_base_class: ClassVar[type] = LibreYOLOModel

    def __init__(
        self,
        model: LibreYOLOModel,
        data: DataModule | PathLike,
        work_dir: PathLike | None = None,
        device: str | DeviceType = "auto",
        checkpoint: PathLike | None = None,
        train_args: dict[str, Any] | None = None,
        export_args: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        if not isinstance(model, LibreYOLOModel):
            msg = f"model must be a LibreYOLOModel instance, got {type(model)}"
            raise TypeError(msg)
        self._model = model
        self._work_dir = Path(work_dir or "./getitune-workspace").resolve()
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._device = self._resolve_device(device)
        self._device_str = str(self._device)
        self._kwargs = dict(kwargs)
        self._train_args = dict(train_args or {})
        self._export_args = dict(export_args or {})
        self._last_train_checkpoint: Path | None = None

        if checkpoint is not None:
            self._model.load_checkpoint(checkpoint)

        if isinstance(data, DataModule):
            self._datamodule: DataModule | None = data
            self._data_root: Path | None = None
        elif isinstance(data, (str, os.PathLike)):
            self._datamodule = None
            self._data_root = Path(data)
        else:
            msg = f"data must be DataModule or PathLike, got {type(data)}"
            raise TypeError(msg)

    @staticmethod
    def _resolve_device(device: str | DeviceType) -> torch.device:
        """Resolve a device specification to a torch.device."""
        if isinstance(device, DeviceType):
            device = {
                DeviceType.auto: "auto",
                DeviceType.xpu: "xpu",
                DeviceType.gpu: "cuda",
                DeviceType.cpu: "cpu",
            }.get(device, str(device.value))
        device = str(device).strip().lower()
        if device == "auto":
            if is_xpu_available():
                return torch.device("xpu")
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if device in ("gpu",):
            return torch.device("cuda")
        return torch.device(device)

    @property
    def work_dir(self) -> PathLike:
        """Working directory."""
        return self._work_dir

    @property
    def model(self) -> LibreYOLOModel:
        """The wrapped LibreYOLO model."""
        return self._model

    @property
    def datamodule(self) -> DATA:
        """The attached DataModule or data root."""
        if self._datamodule is not None:
            return self._datamodule
        if self._data_root is not None:
            return self._data_root
        msg = "No DataModule or data_root configured"
        raise ValueError(msg)

    @property
    def best_checkpoint(self) -> Path | None:
        """Path to the best checkpoint produced by training, if any."""
        if self._last_train_checkpoint is not None and self._last_train_checkpoint.exists():
            return self._last_train_checkpoint
        canonical = self._work_dir / "best_checkpoint.pt"
        return canonical if canonical.exists() else None

    @staticmethod
    def is_supported(model: MODEL, data: DATA) -> bool:
        """Return True when the model is a LibreYOLOModel and data is supported."""
        return bool(isinstance(model, LibreYOLOModel) and isinstance(data, (DataModule, str, os.PathLike)))

    @classmethod
    def from_config(
        cls,
        config_path: PathLike,
        data: DataModule | PathLike | None = None,
        work_dir: PathLike | None = None,
        device: str | None = None,
        checkpoint: str | None = None,
        task: str | None = None,
        **kwargs,
    ) -> LibreYOLOEngine:
        """Build an engine from a LibreYOLO recipe configuration."""
        del task
        if data is None:
            msg = "data (a DataModule or data-root path) is required for LibreYOLOEngine.from_config."
            raise ValueError(msg)
        with Path(str(config_path)).open() as fh:
            raw = yaml.safe_load(fh) or {}
        recipe_task = raw.get("task")
        configurator = Configurator(data=data, model=Path(str(config_path)), task=recipe_task)
        datamodule = configurator.build_datamodule()
        model = configurator.create_model(datamodule.label_info)
        engine_kwargs: dict[str, Any] = {**kwargs}
        if device is not None:
            engine_kwargs["device"] = device
        if checkpoint is not None:
            engine_kwargs["checkpoint"] = checkpoint
        return configurator.create_engine(model=model, data=datamodule, work_dir=work_dir, **engine_kwargs)

    def _dataset_path(self) -> Path | None:
        if self._datamodule is not None:
            return materialize_dataset(self._datamodule, self._datamodule.task, self._work_dir / "libreyolo-dataset")
        return None

    def train(
        self,
        max_epochs: int | None = None,
        batch: int | None = None,
        lr0: float | None = None,
        patience: int | None = None,
        precision: str | int | None = "16-mixed",
        callbacks: list[object] | None = None,
        devices: list[int] | None = None,
        **kwargs,
    ) -> METRICS:
        """Train the wrapped LibreYOLO model on the Geti dataset."""
        if devices:
            index = devices[0]
            if len(devices) > 1:
                logger.warning("LibreYOLOEngine does not support multi-device; using first device: %s", index)
            if self._device.type != "cpu":
                self._device = torch.device(f"{self._device.type}:{index}")
                self._device_str = str(self._device)

        progress_fn, progress_min, progress_max = self._extract_progress_callback(callbacks)
        explicit: dict[str, Any] = {}
        if max_epochs is not None:
            explicit["epochs"] = int(max_epochs)
        if batch is not None:
            explicit["batch"] = int(batch)
        if lr0 is not None:
            explicit["lr0"] = float(lr0)
        if patience is not None:
            explicit["patience"] = int(patience)

        merged = {**self._model.extra_overrides, **self._kwargs, **self._train_args, **kwargs, **explicit}
        merged.pop("metrics", None)
        merged.pop("precision", None)
        merged.pop("callbacks", None)
        merged.pop("devices", None)
        merged.pop("max_epochs", None)
        optimizer = merged.get("optimizer")
        if isinstance(optimizer, str):
            merged["optimizer"] = optimizer.lower()

        amp = self._precision_to_amp(precision, self._device)
        if amp is not None:
            merged["amp"] = amp
        if amp and self._device.type == "cpu":
            merged["amp"] = False

        dataset_path = self._dataset_path()
        data_arg = str(dataset_path) if dataset_path is not None else str(self._data_root or "")

        metrics_cb = GetiMetricsCallback(
            work_dir=self._work_dir,
            progress_fn=progress_fn,
            progress_min=progress_min,
            progress_max=progress_max,
            metric_keys=self._model.metric_keys,
        )
        libre_model = self._model.libre_model
        train_kwargs: dict[str, Any] = {
            "data": data_arg,
            "epochs": max_epochs if max_epochs is not None else merged.get("epochs", 100),
            "batch": batch if batch is not None else merged.get("batch", 16),
            "imgsz": self._model.imgsz,
            "device": self._device_str,
            "project": str(self._work_dir),
            "name": "train",
            "exist_ok": True,
            "callbacks": [metrics_cb],
        }
        for key in ("epochs", "batch", "callbacks", "data"):
            merged.pop(key, None)
        train_kwargs.update(merged)

        logger.info("Starting LibreYOLO training: model=%s, device=%s", self._model.model_name, self._device_str)
        results = libre_model.train(**train_kwargs)
        checkpoint = self._find_best_checkpoint(results)
        self._record_last_train_checkpoint(checkpoint)
        return self._translate_metrics(results)

    def _find_best_checkpoint(self, results: object) -> Path | None:
        """Locate the best checkpoint reported by LibreYOLO training."""
        if isinstance(results, dict):
            for key in ("best_checkpoint", "best"):
                value = results.get(key)
                if value and Path(str(value)).exists():
                    return Path(str(value))
        for candidate in (
            self._work_dir / "train" / "weights" / "best.pt",
            self._work_dir / "train" / "best.pt",
        ):
            if candidate.exists():
                return candidate
        return None

    def _record_last_train_checkpoint(self, checkpoint: Path | None) -> None:
        """Persist a canonical pointer to the latest best checkpoint."""
        pointer = self._work_dir / self._LAST_TRAIN_CHECKPOINT_FILE
        if checkpoint is None:
            self._last_train_checkpoint = None
            pointer.unlink(missing_ok=True)
            return
        canonical = self._work_dir / "best_checkpoint.pt"
        if canonical.is_symlink():
            canonical.unlink()
        shutil.copyfile(checkpoint, canonical)
        self._last_train_checkpoint = canonical
        pointer.write_text(str(canonical), encoding="utf-8")

    @staticmethod
    def _precision_to_amp(precision: str | int | None, device: torch.device) -> bool | None:
        """Map a Lightning-style precision string to LibreYOLO amp flags."""
        if precision is None:
            return None
        if precision in (
            "16-mixed",
            "16",
            16,
            "bf16-mixed",
            "bf16",
            "16-true",
            "bf16-true",
            "16-mix",
        ):
            if device.type == "cpu":
                logger.warning("precision=%r is not supported on CPU; falling back to FP32", precision)
                return False
            return True
        return False

    def _translate_metrics(self, results: object) -> dict[str, float]:
        """Translate LibreYOLO metric keys into getitune metric names."""
        if not isinstance(results, dict):
            return {}
        translated: dict[str, float] = {}
        key_aliases = {
            "best_mAP50_95": "val/map",
            "best_mAP50": "val/map_50",
            "best_mIoU": "val/mIoU",
        }
        for key, value in results.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            raw_key = str(key)
            mapped = self._model.metric_keys.get(raw_key, key_aliases.get(raw_key, raw_key))
            translated[mapped] = float(value)
        return translated

    @staticmethod
    def _extract_progress_callback(
        callbacks: list[object] | None,
    ) -> tuple[Callable[[float], None] | None, float, float]:
        """Extract progress reporting callback from Lightning-style callbacks."""
        if callbacks is None:
            return None, 0.0, 100.0
        for cb in callbacks:
            fn = getattr(cb, "_on_progress_update", None)
            if fn is not None:
                return fn, getattr(cb, "_min_p", 0.0), getattr(cb, "_max_p", 100.0)
        return None, 0.0, 100.0

    def _eval_dataloader(self, datamodule: DataModule) -> DataLoader:
        """Select the first non-empty test/val/train dataloader."""
        for cfg in (datamodule.test_subset, datamodule.val_subset, datamodule.train_subset):
            subset_name = getattr(cfg, "subset_name", None)
            if subset_name and subset_name in datamodule.subsets and len(datamodule.subsets[subset_name]) > 0:
                if cfg is datamodule.test_subset:
                    return datamodule.test_dataloader()
                if cfg is datamodule.val_subset:
                    return datamodule.val_dataloader()
                return datamodule.train_dataloader()
        msg = "No non-empty subset available for LibreYOLO evaluation."
        raise ValueError(msg)

    @torch.no_grad()
    def _infer_batch(self, batch: SampleBatch) -> list[_TaskPrediction]:
        """Run the underlying LibreYOLO model on a preprocessed getitune batch."""
        if not isinstance(batch.images, torch.Tensor):
            msg = f"Expected batched image tensor, got {type(batch.images)}"
            raise TypeError(msg)
        libre_model = self._model.libre_model
        inner = libre_model.model
        device = self._device
        inner.to(device)
        was_training = inner.training
        inner.eval()
        try:
            images = batch.images.to(device)
            if self._model.task_type == "classification":
                logits = inner(images)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                probs = torch.softmax(logits.float(), dim=-1).cpu()
                return [_TaskPrediction(probs=probs[i]) for i in range(probs.shape[0])]
            if self._model.task_type == "segmentation":
                logits = inner(images)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                if isinstance(logits, dict):
                    logits = next(iter(logits.values()))
                logits = logits.float().cpu()
                return [_TaskPrediction(logits=logits[i]) for i in range(logits.shape[0])]
            if self._model.task_type not in ("detection", "instance_segmentation"):
                msg = f"LibreYOLOEngine inference for task '{self._model.task_type}' is not implemented yet."
                raise NotImplementedError(msg)
            outputs = inner(images)
            if not isinstance(outputs, (tuple, list)):
                outputs = (outputs,)
            imgs_info = batch.imgs_info or []
            results: list[_TaskPrediction] = []
            for i in range(images.shape[0]):
                output_i = tuple(out[i : i + 1] for out in outputs)
                info = imgs_info[i] if i < len(imgs_info) else None
                ori_shape = info.ori_shape if info is not None else tuple(images.shape[-2:])
                postprocess = object.__getattribute__(libre_model, "_postprocess")
                decoded = postprocess(
                    output_i,
                    conf_thres=0.0,
                    iou_thres=float(self._export_args.get("iou_threshold", 0.5)),
                    original_size=(int(ori_shape[1]), int(ori_shape[0])),
                    input_size=self._model.imgsz,
                    max_det=300,
                )
                masks = None
                if self._model.task_type == "instance_segmentation" and "masks" in decoded:
                    masks = torch.as_tensor(decoded["masks"], dtype=torch.bool)
                results.append(
                    _TaskPrediction(
                        boxes=torch.as_tensor(decoded["boxes"], dtype=torch.float32),
                        scores=torch.as_tensor(decoded["scores"], dtype=torch.float32),
                        labels=torch.as_tensor(decoded["classes"], dtype=torch.long),
                        masks=masks,
                    )
                )
            return results
        finally:
            inner.train(was_training)

    def test(
        self,
        data: DataModule | PathLike | None = None,
        checkpoint: PathLike | None = None,
        metric: Callable[[LabelInfo], Metric | MetricCollection] | None = None,
        callbacks: list[object] | None = None,
        **kwargs,
    ) -> METRICS:
        """Evaluate the model on the Geti DataModule with getitune metrics."""
        del kwargs
        if checkpoint is not None:
            self._model.load_checkpoint(checkpoint)
        if isinstance(data, (str, os.PathLike)):
            datamodule = self._build_datamodule_from_text(data)
        elif isinstance(data, DataModule):
            datamodule = data
        else:
            datamodule = self._datamodule
        if datamodule is None:
            msg = "Please provide `data` to LibreYOLOEngine.test()."
            raise RuntimeError(msg)
        if metric is not None:
            return self._test_with_torchmetrics(datamodule, metric, callbacks=callbacks)

        dataset_path = materialize_dataset(datamodule, datamodule.task, self._work_dir / "libreyolo-val-dataset")
        libre_model = self._model.libre_model
        if self._model.task_type == "detection":
            results = libre_model.val(
                data=str(dataset_path),
                batch=min(int(getattr(datamodule.test_subset, "batch_size", 16) or 16), 16),
                imgsz=self._model.imgsz,
                device=self._device_str,
            )
            return self._translate_metrics(results)
        msg = "LibreYOLOEngine.test() requires a metric callable."
        raise RuntimeError(msg)

    def _build_datamodule_from_text(self, data: PathLike) -> DataModule:
        """Build a DataModule from a path (not supported for this backend)."""
        msg = "Pass a DataModule instance to LibreYOLOEngine for library-level testing."
        raise TypeError(msg)

    def _test_with_torchmetrics(
        self,
        datamodule: DataModule,
        metric_callable: Callable[[LabelInfo], Metric | MetricCollection],
        callbacks: list[object] | None = None,
    ) -> dict[str, float]:
        """Evaluate on a DataModule using a getitune torchmetrics metric callable."""
        label_info = self._model.label_info or datamodule.label_info
        metric: Metric | MetricCollection = metric_callable(label_info)
        device = self._device
        metric = metric.to(device)
        dataloader = self._eval_dataloader(datamodule)
        progress_fn, min_p, max_p = self._extract_progress_callback(callbacks)
        total = len(dataloader)
        for batch_idx, batch in enumerate(dataloader):
            if not isinstance(batch, SampleBatch):
                msg = f"Expected SampleBatch, got {type(batch)}"
                raise TypeError(msg)
            predictions = self._infer_batch(batch)
            self._update_metric(metric, batch, predictions, device)
            if progress_fn is not None and total > 0:
                fraction = min((batch_idx + 1) / total, 1.0)
                progress_fn(min_p + fraction * (max_p - min_p))
        computed = metric.compute()
        return self._format_torchmetrics_results(computed)

    def _update_metric(
        self,
        metric: Metric | MetricCollection,
        batch: SampleBatch,
        predictions: list[_TaskPrediction],
        device: torch.device,
    ) -> None:
        """Update a torchmetrics metric for one batch of predictions."""
        if self._model.task_type == "classification":
            self._update_classification_metric(metric, batch, predictions, device)
        elif self._model.task_type == "detection":
            self._update_detection_metric(metric, batch, predictions, device)
        elif self._model.task_type == "instance_segmentation":
            self._update_instance_segmentation_metric(metric, batch, predictions, device)
        elif self._model.task_type == "segmentation":
            self._update_semantic_segmentation_metric(metric, batch, predictions, device)
        else:
            msg = f"Unsupported task for torchmetrics evaluation: {self._model.task_type}"
            raise NotImplementedError(msg)

    @staticmethod
    def _update_classification_metric(
        metric: Metric | MetricCollection,
        batch: SampleBatch,
        predictions: list[_TaskPrediction],
        device: torch.device,
    ) -> None:
        if batch.labels is None:
            msg = "Classification evaluation requires labels"
            raise TypeError(msg)
        probs_list = [p.probs for p in predictions if p.probs is not None]
        preds = torch.stack(probs_list).to(device)
        targets = torch.stack([lbl.to(device) for lbl in batch.labels]).long().flatten()
        metric.update(preds=preds, target=targets)

    @staticmethod
    def _update_detection_metric(
        metric: Metric | MetricCollection,
        batch: SampleBatch,
        predictions: list[_TaskPrediction],
        device: torch.device,
    ) -> None:
        preds_list = [
            {
                "boxes": pred.boxes.to(device),
                "scores": pred.scores.to(device),
                "labels": pred.labels.to(device),
            }
            for pred in predictions
            if pred.boxes is not None and pred.scores is not None and pred.labels is not None
        ]
        target_list = []
        for i in range(len(predictions)):
            tgt: dict[str, object] = {
                "boxes": torch.zeros((0, 4), device=device),
                "labels": torch.zeros(0, dtype=torch.long, device=device),
            }
            if batch.bboxes is not None and i < len(batch.bboxes):
                tgt["boxes"] = batch.bboxes[i].data.to(device).float()
            if batch.labels is not None and i < len(batch.labels):
                tgt["labels"] = batch.labels[i].to(device).long()
            target_list.append(tgt)
        metric.update(preds=preds_list, target=target_list)

    @staticmethod
    def _update_instance_segmentation_metric(
        metric: Metric | MetricCollection,
        batch: SampleBatch,
        predictions: list[_TaskPrediction],
        device: torch.device,
    ) -> None:
        from getitune.data.utils.structures.mask.mask_util import encode_rle

        preds_list = []
        for pred in predictions:
            if pred.boxes is None or pred.scores is None or pred.labels is None:
                msg = "Instance segmentation prediction is missing boxes, scores, or labels"
                raise RuntimeError(msg)
            pred_masks = []
            if pred.masks is not None and len(pred.masks):
                pred_masks = [encode_rle(mask.detach().cpu().bool()) for mask in pred.masks]
            preds_list.append(
                {
                    "boxes": pred.boxes.to(device),
                    "masks": pred_masks,
                    "scores": pred.scores.to(device),
                    "labels": pred.labels.to(device),
                }
            )
        target_list = []
        for i in range(len(predictions)):
            tgt: dict[str, object] = {
                "boxes": torch.zeros((0, 4), device=device),
                "masks": [],
                "labels": torch.zeros(0, dtype=torch.long, device=device),
            }
            if batch.bboxes is not None and i < len(batch.bboxes):
                tgt["boxes"] = batch.bboxes[i].data.to(device).float()
            if batch.labels is not None and i < len(batch.labels):
                tgt["labels"] = batch.labels[i].to(device).long()
            if batch.masks is not None and i < len(batch.masks):
                masks_tensor = batch.masks[i].data.to(torch.uint8)
                tgt["masks"] = [encode_rle(masks_tensor[j].bool()) for j in range(len(masks_tensor))]
            target_list.append(tgt)
        metric.update(preds=preds_list, target=target_list)

    @staticmethod
    def _update_semantic_segmentation_metric(
        metric: Metric | MetricCollection,
        batch: SampleBatch,
        predictions: list[_TaskPrediction],
        device: torch.device,
    ) -> None:
        if batch.masks is None:
            msg = "Semantic segmentation evaluation requires masks"
            raise TypeError(msg)
        targets = torch.stack(
            [torch.as_tensor(mask.squeeze(0), dtype=torch.int32) for mask in batch.masks],
        ).to(device)
        pred_list = []
        for pred in predictions:
            if pred.logits is None:
                msg = "Semantic prediction is missing logits"
                raise RuntimeError(msg)
            resized = pred.logits.unsqueeze(0)
            if resized.shape[-2:] != targets.shape[-2:]:
                resized = torch.nn.functional.interpolate(
                    resized,
                    size=targets.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            pred_list.append(resized[0].argmax(dim=0))
        preds = torch.stack(pred_list).to(device)
        metric.update(preds=preds.long(), target=targets.long())

    @staticmethod
    def _format_torchmetrics_results(results: dict[str, object]) -> dict[str, float]:
        """Flatten a torchmetrics result dict into test/-prefixed scalars."""
        skip_keys = {"classes", "map_per_class", "mar_100_per_class", "ious"}
        formatted: dict[str, float] = {}

        def _add(prefix: str, value: object) -> None:
            if isinstance(value, dict):
                for key, nested in value.items():
                    if prefix.endswith(f"/{key}"):
                        _add(prefix, nested)
                    else:
                        _add(f"{prefix}/{key}", nested)
                return
            if prefix.rsplit("/", 1)[-1] in skip_keys:
                return
            if isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    formatted[prefix] = value.item()
            elif isinstance(value, (int, float)):
                formatted[prefix] = float(value)

        for name, value in results.items():
            _add(f"test/{name}", value)
        return formatted

    def predict(
        self,
        data: DataModule | PathLike | list[object] | None = None,
        source: str | Path | None = None,
        checkpoint: PathLike | None = None,
        conf: float | None = None,
        iou: float | None = None,
        **kwargs,
    ) -> ANNOTATIONS:
        """Run prediction on a DataModule or source path."""
        del kwargs
        if checkpoint is not None:
            self._model.load_checkpoint(checkpoint)
        if source is not None:
            data = source
        datamodule = data if isinstance(data, DataModule) else self._datamodule
        if datamodule is None and isinstance(data, (str, os.PathLike)):
            return cast("ANNOTATIONS", self._predict_with_source(str(data), conf=conf, iou=iou))
        if datamodule is None:
            msg = "LibreYOLOEngine.predict() requires a DataModule or source path."
            raise ValueError(msg)
        predictions: list[Prediction] = []
        for batch in datamodule.predict_dataloader():
            if not isinstance(batch, SampleBatch):
                msg = f"Expected SampleBatch, got {type(batch)}"
                raise TypeError(msg)
            raw = self._infer_batch(batch)
            imgs_info = batch.imgs_info or []
            for i, pred in enumerate(raw):
                info = imgs_info[i] if i < len(imgs_info) else None
                if info is None:
                    _, h, w = batch.images[i].shape
                    info = _make_image_info(i, (h, w))
                h, w = info.ori_shape
                if self._model.task_type == "segmentation":
                    if pred.logits is None:
                        msg = "Semantic prediction is missing logits"
                        raise RuntimeError(msg)
                    resized = torch.nn.functional.interpolate(
                        pred.logits.unsqueeze(0),
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    )
                    semantic_mask = resized[0].argmax(dim=0).to(torch.uint8).unsqueeze(0)
                    predictions.append(
                        Prediction(
                            image=batch.images[i],
                            img_info=info,
                            masks=tv_tensors.Mask(semantic_mask),
                        )
                    )
                elif self._model.task_type == "classification":
                    if pred.probs is None:
                        msg = "Classification prediction is missing probabilities"
                        raise RuntimeError(msg)
                    probs = pred.probs
                    top = int(torch.argmax(probs).item())
                    predictions.append(
                        Prediction(
                            image=batch.images[i],
                            img_info=info,
                            label=torch.tensor([top], dtype=torch.long),
                            scores=probs,
                        )
                    )
                else:
                    if pred.boxes is None or pred.scores is None or pred.labels is None:
                        msg = "Detection prediction is missing boxes, scores, or labels"
                        raise RuntimeError(msg)
                    boxes = pred.boxes.clone()
                    bboxes = _make_bboxes(boxes, (h, w)) if len(boxes) else None
                    masks = None
                    if self._model.task_type == "instance_segmentation" and pred.masks is not None:
                        masks = tv_tensors.Mask(pred.masks.to(torch.uint8)) if len(pred.masks) else None
                    predictions.append(
                        Prediction(
                            image=batch.images[i],
                            img_info=info,
                            bboxes=bboxes,
                            masks=masks,
                            label=pred.labels,
                            scores=pred.scores,
                        )
                    )
        return cast("ANNOTATIONS", predictions)

    def _predict_with_source(
        self,
        source: str,
        conf: float | None = None,
        iou: float | None = None,
    ) -> list[Prediction]:
        """Run prediction on a source path using LibreYOLO's public predictor."""
        results = self._model.libre_model.predict(
            source=source,
            device=self._device_str,
            conf=conf if conf is not None else 0.25,
            iou=iou if iou is not None else 0.45,
        )
        results = [results] if not isinstance(results, list) else results
        predictions: list[Prediction] = []
        for idx, result in enumerate(results):
            orig = getattr(result, "orig_img", None)
            if orig is not None:
                image = torch.from_numpy(orig).permute(2, 0, 1).float() / 255.0
                h, w = orig.shape[:2]
            else:
                image = torch.zeros(3, 1, 1)
                h, w = 1, 1
            info = _make_image_info(idx, (h, w))
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes):
                xyxy = torch.as_tensor(boxes.xyxy).cpu().float()
                bboxes = _make_bboxes(xyxy, (h, w))
                scores = torch.as_tensor(boxes.conf).cpu().float()
                labels = torch.as_tensor(boxes.cls).cpu().long()
                predictions.append(Prediction(image=image, img_info=info, bboxes=bboxes, label=labels, scores=scores))
            elif getattr(result, "probs", None) is not None:
                probs = torch.as_tensor(result.probs).cpu().float().reshape(-1)
                predictions.append(
                    Prediction(
                        image=image,
                        img_info=info,
                        label=torch.tensor([int(torch.argmax(probs))], dtype=torch.long),
                        scores=probs,
                    )
                )
            else:
                predictions.append(Prediction(image=image, img_info=info))
        return predictions

    def export(
        self,
        checkpoint: PathLike | None = None,
        export_format: ExportFormat = ExportFormat.OPENVINO,
        export_precision: Precision = Precision.FP32,
        export_nms: bool = False,
        **kwargs,
    ) -> Path:
        """Export the model with getitune metadata."""
        del kwargs
        if checkpoint is not None:
            self._model.load_checkpoint(checkpoint)
        elif self._last_train_checkpoint is not None and self._last_train_checkpoint.exists():
            self._model.load_checkpoint(self._last_train_checkpoint)
        else:
            best_pt = self.best_checkpoint
            if best_pt is not None:
                self._model.load_checkpoint(best_pt)
        previous_export_nms = self._model.export_nms
        self._model.export_nms = export_nms
        try:
            return self._model.export(
                output_dir=self._work_dir,
                base_name=self._EXPORTED_MODEL_BASE_NAME,
                export_format=export_format,
                precision=export_precision,
                export_args=self._export_args,
            )
        finally:
            self._model.export_nms = previous_export_nms
