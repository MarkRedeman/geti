# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Anomalib engine implementation (Option A: Normal vs Anomaly classification)."""

from __future__ import annotations

import csv
import logging
import math
import os
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import yaml
from torchvision import tv_tensors

from getitune.backend.anomalib.callbacks import MetricsRecorder, scalar_metrics
from getitune.backend.anomalib.data.materializer import (
    MaterializedDataset,
    materialize_anomaly_dataset,
    materialize_dataset,
)
from getitune.backend.anomalib.models.anomaly import AnomalibAnomalyDetectionModel
from getitune.backend.anomalib.models.base import AnomalibModel
from getitune.backend.anomalib.models.classification import AnomalibClassificationModel
from getitune.backend.anomalib.tools.configurator import Configurator
from getitune.data.entity.base import ImageInfo
from getitune.data.entity.sample import Prediction
from getitune.data.module import DataModule
from getitune.engine.engine import Engine
from getitune.types.device import DeviceType
from getitune.types.export import ExportFormat
from getitune.types.precision import Precision
from getitune.utils.device import is_xpu_available

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from getitune.types import PathLike
    from getitune.types.label import LabelInfo
    from getitune.types.types import ANNOTATIONS, DATA, METRICS, MODEL

logger = logging.getLogger(__name__)


class AnomalibEngine(Engine):
    """Engine backed by Anomalib models.

    Wraps an :class:`AnomalibModel` and a Geti
    :class:`~getitune.data.module.DataModule` (or data-root path), materializes
    the dataset into Anomalib's Folder layout, and delegates fit/export to
    Anomalib lazily.
    """

    _EXPORTED_MODEL_BASE_NAME: ClassVar[str] = "exported_model"
    _LAST_TRAIN_CHECKPOINT_FILE: ClassVar[str] = ".last_train_checkpoint"
    backend_name: ClassVar[str] = "anomalib"
    model_base_class: ClassVar[type] = AnomalibModel

    def __init__(
        self,
        model: AnomalibModel,
        data: DataModule | PathLike,
        work_dir: PathLike | None = None,
        device: str | DeviceType = "auto",
        checkpoint: PathLike | None = None,
        train_args: Mapping[str, Any] | None = None,
        export_args: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """Initialize the Anomalib engine.

        Args:
            model: Anomalib model wrapper.
            data: Geti DataModule or filesystem data-root path.
            work_dir: Directory for checkpoints, exports, and logs.
            device: Device string or :class:`DeviceType` enum.
            checkpoint: Optional checkpoint path to load before training.
            train_args: Training defaults from the recipe/configurator.
            export_args: Export metadata defaults (e.g. confidence_threshold).
            **kwargs: Extra engine overrides.
        """
        if not isinstance(model, AnomalibModel):
            msg = f"model must be an AnomalibModel instance, got {type(model)}"
            raise TypeError(msg)

        self._model = model
        self._work_dir = Path(work_dir or "./getitune-workspace").resolve()
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._device = self._resolve_device(device)
        self._kwargs = dict(kwargs)
        self._train_args = dict(train_args or {})
        self._export_args = dict(export_args or {})
        self._last_train_checkpoint = self._load_last_train_checkpoint()
        self._configured_checkpoint = Path(checkpoint) if checkpoint is not None else None
        self._has_trained = False
        self._materialized_dataset: MaterializedDataset | None = None

        if checkpoint is not None:
            self._model.load_checkpoint(checkpoint)

        if isinstance(data, DataModule):
            self._datamodule: DataModule | None = data
            self._data_root: Path | None = None
        elif isinstance(data, (str, Path)):
            self._datamodule = None
            self._data_root = Path(data)
        else:
            msg = f"data must be DataModule or PathLike, got {type(data)}"
            raise TypeError(msg)

        if self._datamodule is not None:
            intensity_cfg = getattr(self._datamodule, "input_intensity_config", None)
            if intensity_cfg is not None:
                self._model.set_intensity_config(intensity_cfg)

    # ── Public Engine API ─────────────────────────────────────────────────

    def train(
        self,
        max_epochs: int | None = None,
        batch: int | None = None,
        lr0: float | None = None,
        patience: int | None = None,
        precision: str | int | None = "16-mixed",
        callbacks: list[Any] | None = None,
        devices: list[int] | int | None = None,
        epochs: int | None = None,
        lr: float | None = None,
        weight_decay: float | None = None,
        **kwargs,
    ) -> METRICS:
        """Train or fit the Anomalib model.

        Accepts canonical cross-backend arguments (``max_epochs``, ``batch``,
        ``lr0``, ``patience``, ``precision``, ``callbacks``, ``devices``) as
        well as recipe training keys (``epochs``, ``batch``, ``lr``,
        ``weight_decay``). Unknown kwargs are ignored with a warning.

        Returns:
            Flat translated metric dict.
        """
        if devices is not None:
            self._apply_devices(devices)

        resolved_epochs = max_epochs if max_epochs is not None else epochs
        if resolved_epochs is None:
            resolved_epochs = self._train_args.get("epochs")
        if resolved_epochs is None:
            resolved_epochs = 1

        resolved_batch = self._resolve_batch_size(batch)
        resolved_lr = lr0 if lr0 is not None else lr
        if resolved_lr is None:
            resolved_lr = self._train_args.get("lr", self._train_args.get("lr0"))
        resolved_weight_decay = weight_decay if weight_decay is not None else self._train_args.get("weight_decay")
        resolved_patience = patience if patience is not None else self._train_args.get("patience", 0)
        resolved_num_workers = kwargs.pop("num_workers", self._train_args.get("num_workers", 0))

        trainer_kwargs: dict[str, Any] = {}
        for key in ("gradient_clip_val", "accumulate_grad_batches"):
            value = kwargs.pop(key, self._train_args.get(key))
            if value is not None:
                trainer_kwargs[key] = value

        for key, value in kwargs.items():
            logger.warning("Ignoring unsupported training argument '%s'=%r for AnomalibEngine.", key, value)

        combined_callbacks: list[Any] = list(callbacks or [])
        if resolved_patience is not None and int(resolved_patience) > 0:
            from lightning.pytorch.callbacks import EarlyStopping

            combined_callbacks.append(EarlyStopping(monitor="image_AUROC", mode="max", patience=int(resolved_patience)))

        resolved_precision = self._resolve_precision(precision, self._device)
        materialized = self._prepare_materialized_dataset()
        anomalib_datamodule = self._create_folder_datamodule(
            materialized,
            batch=int(resolved_batch),
            num_workers=int(resolved_num_workers),
        )

        module = self._model.module
        self._apply_module_training_overrides(module, resolved_lr, resolved_weight_decay)

        anomalib_engine, recorder = self._create_anomalib_engine(
            epochs=int(resolved_epochs),
            precision=resolved_precision,
            callbacks=combined_callbacks,
            trainer_kwargs=trainer_kwargs,
        )

        logger.info(
            "Starting Anomalib training: model=%s, learning_type=%s, max_epochs=%d, batch=%d, precision=%s",
            self._model.model_name,
            self._model.learning_type,
            int(resolved_epochs),
            int(resolved_batch),
            resolved_precision,
        )

        anomalib_engine.fit(module, datamodule=anomalib_datamodule)
        self._has_trained = True
        best_checkpoint = self._resolve_best_checkpoint(anomalib_engine)
        self._record_last_train_checkpoint(best_checkpoint)
        metrics = self._collect_train_metrics(anomalib_engine, recorder)
        self._write_metrics_csv(metrics, recorder)
        return metrics

    def test(
        self,
        checkpoint: PathLike | None = None,
        metric: Callable[..., Any] | None = None,
        callbacks: list[Any] | None = None,
        **kwargs,
    ) -> METRICS:
        """Evaluate the model on the Geti test dataloader.

        When ``metric`` is provided (a Geti classification metric callable),
        anomaly scores are converted to two-class probabilities and fed to that
        torchmetrics metric. Otherwise basic accuracy and macro F1 are computed.
        """
        if checkpoint is not None:
            self._model.load_checkpoint(checkpoint)
        for key, value in kwargs.items():
            logger.warning("Ignoring unsupported test argument '%s'=%r for AnomalibEngine.", key, value)

        if self._is_native_anomaly:
            return self._test_anomaly(metric=metric, callbacks=callbacks)

        progress_fn, min_p, max_p = self._extract_progress_callback(callbacks)
        datamodule = self._get_geti_datamodule()
        if hasattr(datamodule, "setup") and callable(datamodule.setup):
            datamodule.setup("test")
        dataloader = datamodule.test_dataloader()

        module = self._prepare_module_for_inference()

        metric_obj: Any | None = None
        if metric is not None:
            label_info = self._model.label_info
            if label_info is None:
                label_info = datamodule.label_info
            metric_obj = metric(label_info)
            if hasattr(metric_obj, "to") and callable(metric_obj.to):
                metric_obj = metric_obj.to(self._device)

        total_batches = self._dataloader_length(dataloader)
        correct = 0
        total = 0
        confusion = torch.zeros((2, 2), dtype=torch.long)
        iter_times: list[float] = []
        batch_start = time.perf_counter()

        for batch_index, batch in enumerate(dataloader):
            images = self._batch_images_to_tensor(batch)
            images = images.to(self._device)
            probs = self._predict_probabilities(module, images)
            targets = self._batch_targets(batch, probs.device)

            if metric_obj is not None:
                metric_obj.update(preds=probs, target=targets)
            else:
                predictions = probs.argmax(dim=1)
                correct += int(torch.eq(predictions, targets).sum().item())
                total += int(targets.numel())
                flat = (targets * 2 + predictions).reshape(-1)
                counts = torch.bincount(flat, minlength=4).reshape(2, 2).to(confusion.device)
                confusion += counts.cpu()

            now = time.perf_counter()
            iter_times.append(now - batch_start)
            batch_start = now
            if progress_fn is not None and total_batches > 0:
                fraction = min((batch_index + 1) / total_batches, 1.0)
                progress_fn(min_p + fraction * (max_p - min_p))

        if metric_obj is not None:
            computed = metric_obj.compute()
            results = self._format_metric_results(computed)
        else:
            accuracy = correct / total if total else 0.0
            f1_values: list[float] = []
            for class_index in range(2):
                true_positive = float(confusion[class_index, class_index])
                false_positive = float(confusion[:, class_index].sum() - confusion[class_index, class_index])
                false_negative = float(confusion[class_index, :].sum() - confusion[class_index, class_index])
                denominator = 2.0 * true_positive + false_positive + false_negative
                f1_values.append(2.0 * true_positive / denominator if denominator > 0 else 0.0)
            results = {
                "test/accuracy": float(accuracy),
                "test/f1-score": float(sum(f1_values) / len(f1_values)),
            }

        results.update(self._summarize_iter_times(iter_times))
        return results

    def predict(
        self,
        source: str | Path | None = None,
        conf: float | None = None,
        iou: float | None = None,
        **kwargs,
    ) -> ANNOTATIONS:
        """Run inference and return a list of :class:`Prediction` objects."""
        del iou
        if conf is not None:
            logger.debug("AnomalibEngine.predict ignores conf=%s; predictions use calibrated thresholds.", conf)

        module = self._prepare_module_for_inference()

        if source is not None:
            if self._is_native_anomaly:
                return cast("ANNOTATIONS", self._predict_anomaly_from_source(module, Path(source), **kwargs))
            return cast("ANNOTATIONS", self._predict_from_source(module, Path(source), **kwargs))
        if self._is_native_anomaly:
            return cast("ANNOTATIONS", self._predict_anomaly_from_datamodule(module))
        return cast("ANNOTATIONS", self._predict_from_datamodule(module))

    def export(
        self,
        checkpoint: PathLike | None = None,
        export_format: ExportFormat = ExportFormat.OPENVINO,
        export_precision: Precision = Precision.FP32,
        export_nms: bool = False,
        **kwargs,
    ) -> Path:
        """Export the model to OpenVINO IR or ONNX with embedded metadata."""
        del export_nms
        for key, value in kwargs.items():
            logger.warning("Ignoring unsupported export argument '%s'=%r for AnomalibEngine.", key, value)

        resolved_checkpoint: PathLike | None = checkpoint
        if resolved_checkpoint is None and self._has_trained:
            if self._last_train_checkpoint is not None and self._last_train_checkpoint.exists():
                resolved_checkpoint = self._last_train_checkpoint
        elif resolved_checkpoint is None and self._configured_checkpoint is not None:
            resolved_checkpoint = self._configured_checkpoint
        if (
            resolved_checkpoint is None
            and self._last_train_checkpoint is not None
            and self._last_train_checkpoint.exists()
        ):
            resolved_checkpoint = self._last_train_checkpoint
        if resolved_checkpoint is None:
            canonical = self._work_dir / "best_checkpoint.pt"
            if canonical.exists():
                resolved_checkpoint = canonical
        if resolved_checkpoint is not None:
            self._model.load_checkpoint(resolved_checkpoint)

        logger.info(
            "Exporting Anomalib model: format=%s, precision=%s, checkpoint=%s",
            export_format.value,
            export_precision.value,
            resolved_checkpoint or "current weights",
        )
        return self._model.export(
            output_dir=self._work_dir,
            base_name=self._EXPORTED_MODEL_BASE_NAME,
            export_format=export_format,
            precision=export_precision,
            export_args=self._export_args,
        )

    @staticmethod
    def is_supported(model: MODEL, data: DATA) -> bool:
        """Return ``True`` when *model* is an :class:`AnomalibModel`."""
        return bool(isinstance(model, AnomalibModel) and isinstance(data, (DataModule, str, os.PathLike)))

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
    ) -> AnomalibEngine:
        """Build an engine from an Anomalib recipe configuration file."""
        del task
        if data is None:
            msg = "data (a DataModule or data-root path) is required for AnomalibEngine.from_config."
            raise ValueError(msg)

        with Path(str(config_path)).open() as file_handle:
            raw = yaml.safe_load(file_handle)
        recipe_task: str | None = (raw or {}).get("task")

        configurator = Configurator(data=data, model=Path(str(config_path)), task=recipe_task)
        datamodule = configurator.build_datamodule()
        label_info: LabelInfo = datamodule.label_info
        model = configurator.create_model(label_info)

        engine_kwargs: dict[str, Any] = {**kwargs}
        if device is not None:
            engine_kwargs["device"] = device
        if checkpoint is not None:
            engine_kwargs["checkpoint"] = checkpoint

        return configurator.create_engine(
            model=model,
            data=datamodule,
            work_dir=work_dir,
            **engine_kwargs,
        )

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def work_dir(self) -> PathLike:
        """Working directory."""
        return self._work_dir

    @property
    def model(self) -> AnomalibModel:
        """The wrapped :class:`AnomalibModel`."""
        return self._model

    @property
    def _is_native_anomaly(self) -> bool:
        """Whether the wrapped model uses the native anomaly detection task."""
        return getattr(self._model, "task", None) == "anomaly_detection" or isinstance(
            self._model, AnomalibAnomalyDetectionModel
        )

    @property
    def best_checkpoint(self) -> Path | None:
        """Path to the best model checkpoint after training."""
        if self._last_train_checkpoint is not None and self._last_train_checkpoint.exists():
            return self._last_train_checkpoint
        canonical = self._work_dir / "best_checkpoint.pt"
        return canonical if canonical.exists() else None

    @property
    def datamodule(self) -> DATA:
        """The attached DataModule, or data root path."""
        if self._datamodule is not None:
            return self._datamodule
        if self._data_root is not None:
            return self._data_root
        msg = "No DataModule or data_root configured"
        raise ValueError(msg)

    # ── Data preparation ──────────────────────────────────────────────────

    def _get_geti_datamodule(self) -> DataModule:
        if self._datamodule is not None:
            return self._datamodule
        if self._data_root is None:
            msg = "No DataModule or data_root configured"
            raise ValueError(msg)
        from getitune.types.task import TaskType

        task_value = "ANOMALY_DETECTION" if self._is_native_anomaly else TaskType.MULTI_CLASS_CLS.value
        try:
            task = TaskType(task_value)
        except ValueError as exc:
            if self._is_native_anomaly:
                msg = "Native anomaly detection requires TaskType.ANOMALY_DETECTION to be available."
                raise RuntimeError(msg) from exc
            raise
        self._datamodule = DataModule(
            task=task,
            data_root=str(self._data_root),
            input_size=(self._model.imgsz, self._model.imgsz),
        )
        return self._datamodule

    def _prepare_materialized_dataset(self) -> MaterializedDataset:
        if self._materialized_dataset is None:
            datamodule = self._get_geti_datamodule()
            if self._is_native_anomaly:
                self._materialized_dataset = materialize_anomaly_dataset(
                    datamodule,
                    self._work_dir,
                    reuse=True,
                )
            else:
                self._materialized_dataset = materialize_dataset(
                    datamodule,
                    self._work_dir,
                    is_fit_only=self._model.is_fit_only,
                    reuse=True,
                )
        return self._materialized_dataset

    def _create_folder_datamodule(
        self,
        materialized: MaterializedDataset,
        *,
        batch: int,
        num_workers: int,
    ) -> object:
        try:
            from anomalib.data import Folder
        except ModuleNotFoundError as exc:
            if exc.name == "anomalib" or (exc.name is not None and exc.name.startswith("anomalib.")):
                msg = (
                    "The 'anomalib' package is required to train or evaluate Anomalib models. "
                    "Install the anomalib extra for getitune."
                )
                raise ImportError(msg) from exc
            raise

        folder_kwargs: dict[str, Any] = {
            "name": "getitune-anomalib",
            "root": str(materialized.root),
            "normal_dir": "train/good",
            "normal_test_dir": ["val/good", "test/good"],
            "abnormal_dir": ["val/bad", "test/bad"],
            "train_batch_size": batch,
            "eval_batch_size": batch,
            "num_workers": num_workers,
            "val_split_mode": "same_as_test",
            "test_split_mode": "from_dir",
        }
        if materialized.mask_dirs:
            folder_kwargs["mask_dir"] = [
                path.relative_to(materialized.root).as_posix() for path in materialized.mask_dirs
            ]

        val_mask_dir = (
            materialized.ground_truth_val_bad.relative_to(materialized.root).as_posix()
            if materialized.ground_truth_val_bad is not None
            else None
        )
        test_mask_dir = (
            materialized.ground_truth_test_bad.relative_to(materialized.root).as_posix()
            if materialized.ground_truth_test_bad is not None
            else None
        )

        class GetiAnomalibFolder(Folder):
            """Folder datamodule that keeps validation and test splits separate."""

            def _setup(self, _stage: str | None = None) -> None:
                from anomalib.data.datasets.image.folder import FolderDataset

                common = {"name": self.name, "root": self.root, "extensions": self.extensions}
                self.train_data = FolderDataset(
                    normal_dir=materialized.train_good.relative_to(materialized.root).as_posix(),
                    abnormal_dir=None,
                    normal_test_dir=None,
                    mask_dir=None,
                    split=None,
                    **common,
                )
                self.val_data = FolderDataset(
                    normal_dir=materialized.val_good.relative_to(materialized.root).as_posix(),
                    abnormal_dir=materialized.val_bad.relative_to(materialized.root).as_posix(),
                    normal_test_dir=None,
                    mask_dir=val_mask_dir,
                    split=None,
                    **common,
                )
                self.test_data = FolderDataset(
                    normal_dir=materialized.test_good.relative_to(materialized.root).as_posix(),
                    abnormal_dir=materialized.test_bad.relative_to(materialized.root).as_posix(),
                    normal_test_dir=None,
                    mask_dir=test_mask_dir,
                    split=None,
                    **common,
                )

            def _create_test_split(self) -> None:
                return

            def _create_val_split(self) -> None:
                return

        return GetiAnomalibFolder(**folder_kwargs)

    # ── Anomalib training/export adapters ─────────────────────────────────

    def _create_anomalib_engine(
        self,
        *,
        epochs: int,
        precision: str,
        callbacks: list[Any],
        trainer_kwargs: Mapping[str, Any],
    ) -> tuple[Any, MetricsRecorder]:
        try:
            from anomalib.engine import Engine as AnomalibEngineClass
        except ModuleNotFoundError as exc:
            if exc.name == "anomalib" or (exc.name is not None and exc.name.startswith("anomalib.")):
                msg = (
                    "The 'anomalib' package is required to train Anomalib models. "
                    "Install the anomalib extra for getitune."
                )
                raise ImportError(msg) from exc
            raise

        accelerator, devices = self._lightning_accelerator_and_devices()
        recorder = MetricsRecorder()
        combined_callbacks: list[Any] = [*callbacks, recorder]
        try:
            import anomalib.callbacks

            anomalib_model_checkpoint = anomalib.callbacks.ModelCheckpoint
        except (ImportError, AttributeError):
            anomalib_model_checkpoint = None
        if anomalib_model_checkpoint is not None:
            combined_callbacks.append(
                anomalib_model_checkpoint(
                    dirpath=self._work_dir / "anomalib" / "weights" / "lightning",
                    filename="best",
                    monitor="image_AUROC",
                    mode="max",
                    save_top_k=1,
                    auto_insert_metric_name=False,
                )
            )
        engine_kwargs: dict[str, Any] = {
            "default_root_dir": self._work_dir / "anomalib",
            "logger": False,
            "callbacks": combined_callbacks,
            "max_epochs": int(epochs),
            "accelerator": accelerator,
            "devices": devices,
            "precision": precision,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            **trainer_kwargs,
        }
        if accelerator == "xpu":
            # Lightning's default SingleDeviceStrategy resolves XPU to CPU unless the
            # Anomalib single-XPU strategy is selected explicitly.
            engine_kwargs["strategy"] = "xpu_single"
            if precision in ("16-mixed", "bf16-mixed"):
                from lightning.pytorch.plugins.precision import MixedPrecision

                # BF16 avoids the GradScaler path, which fails for fit-only Anomalib
                # models that do not run a backward pass (e.g. PaDiM/PatchCore).
                engine_kwargs["precision"] = None
                engine_kwargs["plugins"] = [MixedPrecision(precision="bf16-mixed", device="xpu")]
        return AnomalibEngineClass(**engine_kwargs), recorder

    @staticmethod
    def _apply_module_training_overrides(
        module: object,
        lr: object,
        weight_decay: object,
    ) -> None:
        for attr, value in (("lr", lr), ("weight_decay", weight_decay)):
            if value is None or not hasattr(module, attr):
                continue
            try:
                setattr(module, attr, float(cast("Any", value)))
            except (AttributeError, TypeError, ValueError):
                continue

    def _resolve_best_checkpoint(self, anomalib_engine: object) -> Path | None:
        candidates: list[object] = []
        try:
            candidates.append(getattr(anomalib_engine, "best_model_path", None))
        except Exception:
            candidates.append(None)

        trainer = None
        try:
            trainer = getattr(anomalib_engine, "trainer", None)
        except Exception:
            trainer = None
        if trainer is not None:
            callback = getattr(trainer, "checkpoint_callback", None)
            if callback is not None:
                candidates.append(getattr(callback, "best_model_path", None))
                candidates.append(getattr(callback, "last_model_path", None))

        for candidate in candidates:
            if candidate:
                path = Path(str(candidate))
                if path.exists():
                    return path.resolve()

        search_root = self._work_dir / "anomalib"
        if search_root.exists():
            checkpoints = sorted(
                search_root.rglob("*.ckpt"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if checkpoints:
                return checkpoints[0].resolve()
        return None

    def _collect_train_metrics(
        self,
        anomalib_engine: object,
        recorder: MetricsRecorder,
    ) -> dict[str, float]:
        raw: dict[str, object] = {}
        trainer = getattr(anomalib_engine, "trainer", None)
        callback_metrics = getattr(trainer, "callback_metrics", None)
        if isinstance(callback_metrics, Mapping) and callback_metrics:
            raw = {key: value for key, value in callback_metrics.items() if key != "epoch"}
        elif recorder.records:
            last = recorder.records[-1]
            raw = {key: value for key, value in last.items() if key != "epoch"}
        return self._translate_anomalib_metrics(raw, split="val")

    def _write_metrics_csv(
        self,
        final_metrics: Mapping[str, float],
        recorder: MetricsRecorder,
    ) -> Path:
        csv_dir = self._work_dir / "csv" / "version_0"
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / "metrics.csv"

        rows: list[dict[str, object]] = []
        if recorder.records:
            for record in recorder.records:
                epoch = int(cast("Any", record.get("epoch", 0)))
                row: dict[str, object] = {"epoch": epoch, "step": epoch}
                raw = {key: value for key, value in record.items() if key != "epoch"}
                row.update(self._translate_anomalib_metrics(raw, split="val"))
                rows.append(row)
        else:
            row = {"epoch": 0, "step": 0}
            row.update(final_metrics)
            rows.append(row)

        extra_keys = sorted({key for row in rows for key in row if key not in {"epoch", "step"}})
        fieldnames = ["epoch", "step", *extra_keys]
        with csv_path.open("w", encoding="utf-8", newline="") as file_handle:
            writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return csv_path

    def _record_last_train_checkpoint(self, checkpoint: Path | None) -> None:
        checkpoint_file = self._work_dir / self._LAST_TRAIN_CHECKPOINT_FILE
        if checkpoint is None:
            self._last_train_checkpoint = None
            if checkpoint_file.exists():
                checkpoint_file.unlink()
            return

        canonical_path = self._work_dir / "best_checkpoint.pt"
        if canonical_path.is_symlink():
            canonical_path.unlink()
        if checkpoint.resolve() != canonical_path.resolve():
            shutil.copyfile(checkpoint, canonical_path)
        self._last_train_checkpoint = canonical_path
        checkpoint_file.write_text(str(canonical_path), encoding="utf-8")

    def _load_last_train_checkpoint(self) -> Path | None:
        checkpoint_file = self._work_dir / self._LAST_TRAIN_CHECKPOINT_FILE
        if not checkpoint_file.exists():
            return None
        checkpoint_text = checkpoint_file.read_text(encoding="utf-8").strip()
        if not checkpoint_text:
            return None
        checkpoint = Path(checkpoint_text)
        if checkpoint.exists():
            return checkpoint
        logger.warning("Ignoring stale checkpoint pointer: %s", checkpoint)
        return None

    # ── Native anomaly detection helpers ──────────────────────────────────

    def _test_anomaly(
        self,
        *,
        metric: Callable[..., Any] | None,
        callbacks: list[Any] | None,
    ) -> dict[str, float]:
        """Evaluate a native anomaly model with Geti anomaly metric semantics."""
        progress_fn, min_p, max_p = self._extract_progress_callback(callbacks)
        datamodule = self._get_geti_datamodule()
        if hasattr(datamodule, "setup") and callable(datamodule.setup):
            datamodule.setup("test")
        dataloader = datamodule.test_dataloader()

        module = self._prepare_module_for_inference()

        label_info = self._model.label_info
        if label_info is None:
            label_info = datamodule.label_info

        metric_factory: Callable[..., Any] | None = cast("Callable[..., Any]", metric) if metric is not None else None
        if metric_factory is None:
            try:
                from getitune.metrics.anomaly import AnomalyDetectionMetricCallable
            except ImportError as exc:
                msg = (
                    "AnomalyDetectionMetricCallable is required to evaluate native anomaly models "
                    "when no metric callable is provided."
                )
                raise RuntimeError(msg) from exc
            metric_factory = cast("Callable[..., Any]", AnomalyDetectionMetricCallable)
        metric_obj = metric_factory(label_info)
        if hasattr(metric_obj, "to") and callable(metric_obj.to):
            metric_obj = metric_obj.to(self._device)

        thresholds = self._model.extract_thresholds(module)
        total_batches = self._dataloader_length(dataloader)
        iter_times: list[float] = []
        batch_start = time.perf_counter()

        for batch_index, batch in enumerate(dataloader):
            images = self._batch_images_to_tensor(batch).to(self._device)
            output = self._compute_model_output(module, images)
            batch_size = int(images.shape[0])
            raw_scores = self._extract_scores(output, batch_size)
            probs = self._anomaly_probability(raw_scores, thresholds).to(self._device)
            targets = self._batch_targets(batch, probs.device)
            target_masks = self._batch_target_masks(batch, batch_size, probs.device)
            pred_masks = self._batch_pred_masks(output, batch_size, thresholds, target_masks, probs.device)
            metric_obj.update(preds=probs, target=targets, pred_masks=pred_masks, target_masks=target_masks)

            now = time.perf_counter()
            iter_times.append(now - batch_start)
            batch_start = now
            if progress_fn is not None and total_batches > 0:
                fraction = min((batch_index + 1) / total_batches, 1.0)
                progress_fn(min_p + fraction * (max_p - min_p))

        computed = metric_obj.compute()
        results = self._format_metric_results(computed)
        results.update(self._summarize_iter_times(iter_times))
        return results

    @staticmethod
    def _anomaly_probability(scores: torch.Tensor, thresholds: Mapping[str, float]) -> torch.Tensor:
        threshold = float(thresholds.get("image_threshold", 0.5))
        scale = float(thresholds.get("normalization_scale", 1.0))
        if not math.isfinite(scale) or scale <= 0:
            scale = 1.0
        return torch.clamp((scores - (threshold - scale / 2.0)) / scale, 0.0, 1.0)

    def _compute_model_output(self, module: object, images: torch.Tensor) -> object:
        with torch.no_grad():
            pre_processor = getattr(module, "pre_processor", None)
            processed = pre_processor(images) if callable(pre_processor) else images
            if not isinstance(processed, torch.Tensor):
                processed = torch.as_tensor(processed, device=images.device)
            inner_model = getattr(module, "model", None)
            return inner_model(processed) if callable(inner_model) else cast("Any", module)(processed)

    @staticmethod
    def _get_output_field(output: object, name: str) -> object | None:
        if isinstance(output, Mapping):
            return output.get(name)
        return getattr(output, name, None)

    @classmethod
    def _extract_batch_map(cls, value: object, batch_size: int) -> torch.Tensor | None:
        if value is None:
            return None
        tensor: torch.Tensor
        if isinstance(value, (list, tuple)):
            try:
                tensor = torch.stack([torch.as_tensor(cast("Any", item)).detach().float() for item in value])
            except (RuntimeError, TypeError, ValueError):
                return None
        else:
            tensor = torch.as_tensor(cast("Any", value)).detach().float()
        if tensor.ndim <= 1:
            return None
        if tensor.ndim == 2:
            result = tensor.unsqueeze(0)
            return result if batch_size == 1 else result.expand(batch_size, *tensor.shape)
        if tensor.ndim == 3:
            if tensor.shape[0] == batch_size:
                result = tensor
            elif tensor.shape[0] == 1:
                result = tensor.expand(batch_size, *tensor.shape[1:])
            elif tensor.shape[1] == batch_size:
                result = tensor.permute(1, 0, 2)
            else:
                result = tensor[:batch_size]
            return result
        if tensor.shape[0] == batch_size:
            result = tensor.reshape(batch_size, -1, *tensor.shape[-2:]).amax(dim=1)
        elif tensor.shape[1] == batch_size:
            permuted = tensor.permute(1, 0, *range(2, tensor.ndim))
            result = permuted.reshape(batch_size, -1, *permuted.shape[-2:]).amax(dim=1)
        elif batch_size == 1:
            result = tensor.reshape(1, -1, *tensor.shape[-2:]).amax(dim=1)
        else:
            result = tensor.reshape(tensor.shape[0], -1, *tensor.shape[-2:]).amax(dim=1)
        return result

    @classmethod
    def _batch_pred_masks(
        cls,
        output: object,
        batch_size: int,
        thresholds: Mapping[str, float],
        target_masks: list[torch.Tensor] | None,
        device: torch.device,
    ) -> list[torch.Tensor] | None:
        mask_tensor = cls._extract_batch_map(cls._get_output_field(output, "pred_mask"), batch_size)
        if mask_tensor is not None:
            binary = mask_tensor > 0
        else:
            anomaly_map = cls._extract_batch_map(cls._get_output_field(output, "anomaly_map"), batch_size)
            if anomaly_map is None and isinstance(output, torch.Tensor):
                anomaly_map = cls._extract_batch_map(output, batch_size)
            if anomaly_map is None:
                return None
            pixel_threshold = float(thresholds.get("pixel_threshold", thresholds.get("image_threshold", 0.5)))
            pixel_min = float(thresholds.get("pixel_min", 0.0))
            pixel_max = float(
                thresholds.get("pixel_max", pixel_min + float(thresholds.get("normalization_scale", 1.0)))
            )
            pixel_scale = pixel_max - pixel_min
            if not math.isfinite(pixel_scale) or pixel_scale <= 0:
                pixel_scale = float(thresholds.get("normalization_scale", 1.0))
            if not math.isfinite(pixel_scale) or pixel_scale <= 0:
                pixel_scale = 1.0
            normalized = torch.clamp((anomaly_map - (pixel_threshold - pixel_scale / 2.0)) / pixel_scale, 0.0, 1.0)
            binary = normalized >= 0.5

        masks: list[torch.Tensor] = []
        for index in range(binary.shape[0]):
            mask = binary[index]
            while mask.ndim > 2:
                mask = mask.any(dim=0) if mask.shape[0] > 1 else mask[0]
            if target_masks is not None and index < len(target_masks):
                target_shape = tuple(int(size) for size in target_masks[index].shape[-2:])
                if tuple(mask.shape) != target_shape:
                    resized = torch.nn.functional.interpolate(
                        mask.float()[None, None],
                        size=target_shape,
                        mode="nearest",
                    )[0, 0]
                    mask = resized >= 0.5
            masks.append(mask.to(device=device, dtype=torch.bool))
        while masks and len(masks) < batch_size:
            masks.append(torch.zeros_like(masks[0]))
        return masks or None

    @staticmethod
    def _batch_mask_items(raw_masks: object, batch_size: int) -> list[object]:
        if raw_masks is None:
            return []
        if isinstance(raw_masks, (list, tuple)):
            return list(raw_masks)
        if not isinstance(raw_masks, torch.Tensor):
            return [raw_masks]
        tensor = raw_masks.detach()
        if tensor.ndim == 2:
            return [tensor]
        if tensor.ndim == 3:
            if tensor.shape[0] == batch_size:
                items: list[object] = list(tensor)
            elif batch_size == 1:
                items = [tensor[0]]
            elif tensor.shape[1] == batch_size:
                items = list(tensor.permute(1, 0, 2))
            else:
                items = [tensor]
            return items
        if tensor.ndim >= 4:
            if tensor.shape[0] == batch_size:
                return list(tensor)
            if tensor.shape[1] == batch_size:
                return list(tensor.permute(1, 0, *range(2, tensor.ndim)))
        return list(tensor)

    def _batch_target_masks(self, batch: object, batch_size: int, device: torch.device) -> list[torch.Tensor] | None:
        raw_masks = getattr(batch, "masks", None)
        if raw_masks is None and isinstance(batch, Mapping):
            raw_masks = batch.get("masks")
        if raw_masks is None:
            return None
        items = self._batch_mask_items(raw_masks, batch_size)
        if not items:
            return None
        masks: list[torch.Tensor] = []
        for item in items:
            mask = torch.as_tensor(cast("Any", item)).detach()
            while mask.ndim > 2:
                if mask.shape[0] == 1:
                    mask = mask[0]
                elif mask.dtype == torch.bool:
                    mask = mask.any(dim=0)
                else:
                    mask = mask.amax(dim=0)
            if mask.ndim != 2:
                continue
            masks.append(mask.to(device=device))
        if not masks:
            return None
        while len(masks) < batch_size:
            masks.append(torch.zeros_like(masks[0]))
        return masks[:batch_size]

    @staticmethod
    def _resize_mask_to_shape(mask: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        height, width = int(shape[0]), int(shape[1])
        if tuple(mask.shape) == (height, width):
            return mask
        resized = torch.nn.functional.interpolate(
            mask.float()[None, None],
            size=(height, width),
            mode="nearest",
        )[0, 0]
        return resized >= 0.5

    def _predict_anomaly_from_datamodule(self, module: object) -> list[Prediction]:
        datamodule = self._get_geti_datamodule()
        if hasattr(datamodule, "setup") and callable(datamodule.setup):
            datamodule.setup("predict")
        dataloader = datamodule.predict_dataloader()
        thresholds = self._model.extract_thresholds(module)
        predictions: list[Prediction] = []
        for batch in dataloader:
            images = self._batch_images_to_tensor(batch)
            output = self._compute_model_output(module, images.to(self._device))
            batch_size = int(images.shape[0])
            raw_scores = self._extract_scores(output, batch_size)
            probs = self._anomaly_probability(raw_scores, thresholds).to(self._device)
            pred_masks = self._batch_pred_masks(output, batch_size, thresholds, None, probs.device)
            imgs_info = cast("Sequence[ImageInfo | None] | None", getattr(batch, "imgs_info", None))
            for idx in range(batch_size):
                image = images[idx].detach().cpu()
                img_info = imgs_info[idx] if imgs_info is not None and idx < len(imgs_info) else None
                if img_info is None:
                    _, height, width = image.shape
                    img_info = ImageInfo(img_idx=idx, img_shape=(height, width), ori_shape=(height, width))
                target_shape_raw = img_info.ori_shape or img_info.img_shape or (image.shape[-2], image.shape[-1])
                target_shape = (int(target_shape_raw[0]), int(target_shape_raw[1]))
                if pred_masks is not None:
                    mask = pred_masks[idx].detach().cpu()
                else:
                    mask = torch.zeros(target_shape, dtype=torch.bool)
                mask = self._resize_mask_to_shape(mask, target_shape)
                anomaly_probability = float(probs[idx].detach().cpu().item())
                label = torch.tensor([1 if anomaly_probability >= 0.5 else 0], dtype=torch.long)
                scores = torch.tensor([anomaly_probability], dtype=torch.float32)
                predictions.append(
                    Prediction(
                        image=tv_tensors.Image(image),
                        img_info=img_info,
                        label=label,
                        scores=scores,
                        masks=tv_tensors.Mask(mask.to(dtype=torch.uint8)),
                    )
                )
        return predictions

    def _predict_anomaly_from_source(self, module: object, source: Path, **kwargs) -> list[Prediction]:
        if not source.exists():
            msg = f"Prediction source not found: {source}"
            raise FileNotFoundError(msg)

        if source.is_dir():
            extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
            files = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in extensions)
            if not files:
                msg = f"No supported image files found in prediction source directory: {source}"
                raise ValueError(msg)
        elif source.is_file():
            files = [source]
        else:
            msg = f"Unsupported prediction source: {source}"
            raise ValueError(msg)

        import numpy as np
        from PIL import Image

        batch_size = int(kwargs.get("batch", 16) or 16)
        thresholds = self._model.extract_thresholds(module)
        predictions: list[Prediction] = []
        for start in range(0, len(files), batch_size):
            chunk = files[start : start + batch_size]
            tensors: list[torch.Tensor] = []
            shapes: list[tuple[int, int]] = []
            for path in chunk:
                with Image.open(path) as img:
                    array = np.asarray(img.convert("RGB"))
                height, width = array.shape[:2]
                shapes.append((height, width))
                tensors.append(torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 255.0)
            images = torch.stack(tensors)
            output = self._compute_model_output(module, images.to(self._device))
            chunk_size = int(images.shape[0])
            raw_scores = self._extract_scores(output, chunk_size)
            probs = self._anomaly_probability(raw_scores, thresholds).to(self._device)
            pred_masks = self._batch_pred_masks(output, chunk_size, thresholds, None, probs.device)
            for offset, shape in enumerate(shapes):
                idx = start + offset
                image = images[offset].detach().cpu()
                if pred_masks is not None:
                    mask = pred_masks[offset].detach().cpu()
                else:
                    mask = torch.zeros(shape, dtype=torch.bool)
                mask = self._resize_mask_to_shape(mask, shape)
                anomaly_probability = float(probs[offset].detach().cpu().item())
                label = torch.tensor([1 if anomaly_probability >= 0.5 else 0], dtype=torch.long)
                scores = torch.tensor([anomaly_probability], dtype=torch.float32)
                img_info = ImageInfo(img_idx=idx, img_shape=shape, ori_shape=shape)
                predictions.append(
                    Prediction(
                        image=tv_tensors.Image(image),
                        img_info=img_info,
                        label=label,
                        scores=scores,
                        masks=tv_tensors.Mask(mask.to(dtype=torch.uint8)),
                    )
                )
        return predictions

    # ── Inference helpers ─────────────────────────────────────────────────

    def _predict_from_datamodule(self, module: object) -> list[Prediction]:
        datamodule = self._get_geti_datamodule()
        if hasattr(datamodule, "setup") and callable(datamodule.setup):
            datamodule.setup("predict")
        dataloader = datamodule.predict_dataloader()
        predictions: list[Prediction] = []
        for batch in dataloader:
            images = self._batch_images_to_tensor(batch)
            probs = self._predict_probabilities(module, images.to(self._device))
            imgs_info = cast("Sequence[ImageInfo | None] | None", getattr(batch, "imgs_info", None))
            batch_size = int(images.shape[0])
            for idx in range(batch_size):
                image = images[idx].detach().cpu()
                img_info = imgs_info[idx] if imgs_info is not None and idx < len(imgs_info) else None
                if img_info is None:
                    _, height, width = image.shape
                    img_info = ImageInfo(img_idx=idx, img_shape=(height, width), ori_shape=(height, width))
                scores = probs[idx].detach().cpu().float()
                label = torch.tensor([int(scores.argmax().item())], dtype=torch.long)
                predictions.append(
                    Prediction(
                        image=tv_tensors.Image(image),
                        img_info=img_info,
                        label=label,
                        scores=scores,
                    )
                )
        return predictions

    def _predict_from_source(self, module: object, source: Path, **kwargs) -> list[Prediction]:
        if not source.exists():
            msg = f"Prediction source not found: {source}"
            raise FileNotFoundError(msg)

        if source.is_dir():
            extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
            files = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in extensions)
            if not files:
                msg = f"No supported image files found in prediction source directory: {source}"
                raise ValueError(msg)
        elif source.is_file():
            files = [source]
        else:
            msg = f"Unsupported prediction source: {source}"
            raise ValueError(msg)

        import numpy as np
        from PIL import Image

        batch_size = int(kwargs.get("batch", 16) or 16)
        predictions: list[Prediction] = []
        for start in range(0, len(files), batch_size):
            chunk = files[start : start + batch_size]
            tensors: list[torch.Tensor] = []
            shapes: list[tuple[int, int]] = []
            for path in chunk:
                with Image.open(path) as img:
                    array = np.asarray(img.convert("RGB"))
                height, width = array.shape[:2]
                shapes.append((height, width))
                tensors.append(torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 255.0)
            images = torch.stack(tensors)
            probs = self._predict_probabilities(module, images.to(self._device))
            for offset, (height, width) in enumerate(shapes):
                idx = start + offset
                image = images[offset].detach().cpu()
                scores = probs[offset].detach().cpu().float()
                label = torch.tensor([int(scores.argmax().item())], dtype=torch.long)
                img_info = ImageInfo(img_idx=idx, img_shape=(height, width), ori_shape=(height, width))
                predictions.append(
                    Prediction(
                        image=tv_tensors.Image(image),
                        img_info=img_info,
                        label=label,
                        scores=scores,
                    )
                )
        return predictions

    @staticmethod
    def _batch_images_to_tensor(batch: object) -> torch.Tensor:
        images = cast("Any", getattr(batch, "images", None))
        if images is None:
            msg = "Expected batch to expose 'images'"
            raise TypeError(msg)
        if isinstance(images, torch.Tensor):
            return images.detach().float()
        if isinstance(images, (list, tuple)):
            return torch.stack([torch.as_tensor(image).detach().float() for image in images])
        return torch.as_tensor(images).detach().float()

    def _batch_targets(self, batch: object, device: torch.device) -> torch.Tensor:
        labels = cast("Any", getattr(batch, "labels", None))
        if labels is None:
            msg = "Evaluation requires labeled batches (batch.labels)"
            raise TypeError(msg)
        if isinstance(labels, torch.Tensor):
            if labels.ndim == 0:
                labels = labels.reshape(1)
            return labels.to(device=device, dtype=torch.long).reshape(-1)
        values = [self._label_to_int(label) for label in labels]
        return torch.tensor(values, dtype=torch.long, device=device)

    @staticmethod
    def _label_to_int(label: object) -> int:
        if isinstance(label, torch.Tensor):
            if label.numel() == 0:
                return 0
            return int(label.reshape(-1)[0].item())
        if isinstance(label, (list, tuple)):
            if not label:
                return 0
            return AnomalibEngine._label_to_int(label[0])
        if hasattr(label, "item"):
            return int(cast("Any", label).item())
        return int(cast("Any", label))

    def _predict_probabilities(self, module: object, images: torch.Tensor) -> torch.Tensor:
        scores = self._compute_raw_scores(module, images)
        thresholds = self._model.extract_thresholds(module)
        threshold = thresholds["image_threshold"]
        scale = thresholds["normalization_scale"]
        p_anomaly = torch.clamp((scores - (threshold - scale / 2.0)) / scale, 0.0, 1.0)
        probabilities = torch.empty((scores.shape[0], 2), dtype=scores.dtype, device=scores.device)
        normal_idx = self._model.normal_index
        anomaly_idx = self._model.anomaly_index
        probabilities[:, normal_idx] = 1.0 - p_anomaly
        probabilities[:, anomaly_idx] = p_anomaly
        return probabilities

    def _compute_raw_scores(self, module: object, images: torch.Tensor) -> torch.Tensor:
        batch_size = int(images.shape[0])
        output = self._compute_model_output(module, images)
        return self._extract_scores(output, batch_size)

    def _extract_scores(self, output: object, batch_size: int) -> torch.Tensor:
        score: object = None
        anomaly_map: object = None
        if isinstance(output, Mapping):
            score = output.get("pred_score")
            anomaly_map = output.get("anomaly_map")
        else:
            score = getattr(output, "pred_score", None)
            if score is None:
                anomaly_map = getattr(output, "anomaly_map", None)

        if score is None and anomaly_map is not None:
            anomaly_map_tensor = torch.as_tensor(cast("Any", anomaly_map))
            if anomaly_map_tensor.ndim <= 1:
                score = anomaly_map_tensor
            elif anomaly_map_tensor.ndim == 2 and batch_size == 1:
                score = anomaly_map_tensor.amax().reshape(1)
            else:
                score = anomaly_map_tensor.reshape(anomaly_map_tensor.shape[0], -1).amax(dim=1)
        if score is None and isinstance(output, torch.Tensor):
            if output.ndim <= 1:
                score = output
            elif output.ndim == 2 and batch_size == 1:
                score = output.amax().reshape(1)
            else:
                score = output.reshape(output.shape[0], -1).amax(dim=1)
        if score is None:
            msg = f"Could not extract anomaly score from Anomalib output of type {type(output).__name__}"
            raise TypeError(msg)

        scores = torch.as_tensor(cast("Any", score)).detach().float()
        if scores.ndim == 0:
            scores = scores.reshape(1)
        if scores.ndim > 1:
            scores = scores.reshape(-1)
        if scores.numel() == 1 and batch_size > 1:
            scores = scores.expand(batch_size)
        return scores

    # ── Generic helpers ───────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str | DeviceType) -> torch.device:
        if isinstance(device, DeviceType):
            device = {
                DeviceType.auto: "auto",
                DeviceType.xpu: "xpu",
                DeviceType.gpu: "cuda",
                DeviceType.cpu: "cpu",
            }.get(device, str(device.value))
        device_str = str(device).strip().lower()
        if device_str == "auto":
            if is_xpu_available():
                return torch.device("xpu")
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if device_str == "xpu":
            return torch.device("xpu")
        if device_str in ("cuda", "gpu"):
            return torch.device("cuda")
        if device_str.isdigit():
            return torch.device(f"cuda:{device_str}")
        return torch.device(device_str)

    def _prepare_module_for_inference(self) -> object:
        """Load the wrapped module, move it to the configured device, and switch to eval mode."""
        module = self._model.module
        to_device = getattr(module, "to", None)
        if callable(to_device):
            module = to_device(self._device)
        eval_fn = getattr(module, "eval", None)
        if callable(eval_fn):
            eval_fn()
        return module

    def _resolve_batch_size(self, batch: int | None) -> int:
        resolved_batch = batch if batch is not None else self._train_args.get("batch", 32)
        resolved_batch = int(resolved_batch)
        normalized_name = self._model.model_name.replace("_", "").replace("-", "").lower()
        if normalized_name == "efficientad" and resolved_batch != 1:
            logger.warning(
                "EfficientAd requires a training batch size of 1; overriding batch=%s to 1.",
                resolved_batch,
            )
            return 1
        return resolved_batch

    def _apply_devices(self, devices: list[int] | int) -> None:
        if isinstance(devices, int):
            if devices > 1:
                logger.warning("AnomalibEngine supports a single device; ignoring devices=%s", devices)
            return
        if not devices:
            return
        index = devices[0]
        if len(devices) > 1:
            logger.warning("AnomalibEngine does not support multi-device; using first device: %s", index)
        if self._device.type != "cpu":
            self._device = torch.device(self._device.type, int(index))

    def _lightning_accelerator_and_devices(self) -> tuple[str, int | list[int]]:
        if self._device.type == "cuda":
            accelerator = "gpu"
        elif self._device.type == "xpu":
            accelerator = "xpu"
        elif self._device.type == "cpu":
            accelerator = "cpu"
        elif self._device.type == "mps":
            accelerator = "mps"
        else:
            accelerator = "auto"
        if self._device.index is not None and self._device.type in ("cuda", "xpu"):
            return accelerator, [self._device.index]
        return accelerator, 1

    @staticmethod
    def _resolve_precision(precision: str | int | None, device: torch.device) -> str:
        if precision is None:
            return "32-true"
        precision_text = str(precision).strip().lower()
        mapping = {
            "32": "32-true",
            "32-true": "32-true",
            "16": "16-mixed",
            "16-mixed": "16-mixed",
            "bf16": "bf16-mixed",
            "bf16-mixed": "bf16-mixed",
            "64": "64-true",
            "64-true": "64-true",
            "16-true": "16-true",
            "bf16-true": "bf16-true",
        }
        resolved = mapping.get(precision_text)
        if resolved is None:
            logger.warning("Unsupported precision %r for AnomalibEngine; falling back to 32-true.", precision)
            resolved = "32-true"
        if device.type == "cpu" and resolved in ("16-mixed", "bf16-mixed", "16-true", "bf16-true"):
            logger.warning(
                "precision=%r is not supported on CPU; falling back to FP32 (32-true).",
                precision,
            )
            resolved = "32-true"
        return resolved

    @staticmethod
    def _extract_progress_callback(
        callbacks: list[Any] | None,
    ) -> tuple[Callable[[float], None] | None, float, float]:
        if callbacks is None:
            return None, 0.0, 100.0
        for callback in callbacks:
            fn = getattr(callback, "_on_progress_update", None)
            if fn is not None:
                min_p = float(getattr(callback, "_min_p", 0.0))
                max_p = float(getattr(callback, "_max_p", 100.0))
                return cast("Callable[[float], None]", fn), min_p, max_p
        return None, 0.0, 100.0

    @staticmethod
    def _dataloader_length(dataloader: object) -> int:
        try:
            return len(cast("Any", dataloader))
        except TypeError:
            return 0

    @staticmethod
    def _summarize_iter_times(iter_times: list[float]) -> dict[str, float]:
        if not iter_times:
            return {}
        trimmed = iter_times[1:] if len(iter_times) > 1 else iter_times
        return {"test/iter_time": sum(trimmed) / len(trimmed)}

    @staticmethod
    def _translate_anomalib_metrics(raw: Mapping[str, object], split: str = "val") -> dict[str, float]:
        translated: dict[str, float] = {}
        for key, value in scalar_metrics(dict(raw)).items():
            clean_key = key.strip()
            if clean_key.startswith(("test/", "val/", "train/")):
                out_key = clean_key
            elif clean_key.startswith("train_"):
                out_key = f"train/{clean_key.removeprefix('train_')}"
            else:
                out_key = f"{split}/{clean_key}"
            translated[out_key] = float(value)
        return translated

    @staticmethod
    def _format_metric_results(results: object) -> dict[str, float]:
        skip_keys = {"classes", "map_per_class", "mar_100_per_class", "ious"}
        formatted: dict[str, float] = {}

        def add(prefix: str, value: object) -> None:
            if isinstance(value, Mapping):
                for key, nested in value.items():
                    key_str = str(key)
                    if prefix.endswith(f"/{key_str}"):
                        add(prefix, nested)
                    else:
                        add(f"{prefix}/{key_str}", nested)
                return
            if prefix.rsplit("/", 1)[-1] in skip_keys:
                return
            if isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    formatted[prefix] = float(value.detach().cpu().item())
                return
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                formatted[prefix] = float(value)

        if isinstance(results, Mapping):
            for name, value in results.items():
                add(f"test/{name}", value)
        elif isinstance(results, torch.Tensor) and results.numel() == 1:
            formatted["test/metric"] = float(results.detach().cpu().item())
        elif isinstance(results, (int, float)):
            formatted["test/metric"] = float(results)
        return formatted


__all__ = ["AnomalibAnomalyDetectionModel", "AnomalibClassificationModel", "AnomalibEngine"]
