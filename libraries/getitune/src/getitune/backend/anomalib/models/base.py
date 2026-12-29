# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Base wrapper for Anomalib models used by :class:`AnomalibEngine`."""

from __future__ import annotations

import copy
import inspect
import logging
import math
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

from getitune.backend.anomalib.labels import resolve_normal_anomaly_indices
from getitune.backend.anomalib.models.capabilities import (
    ModelCapabilities,
    get_capabilities,
    get_model_class,
)
from getitune.backend.lightning.models.base import DataInputParams
from getitune.config.data import IntensityConfig
from getitune.types.export import ExportFormat, TaskLevelExportParameters
from getitune.types.label import LabelInfo, LabelInfoTypes
from getitune.types.precision import Precision

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from getitune.backend.anomalib.exporter import AnomalibModelExporter
    from getitune.types import PathLike


class AnomalibModel:
    """Wrapper around an Anomalib ``LightningModule``.

    The Anomalib package is imported lazily inside :meth:`module`,
    :meth:`load_checkpoint` and :meth:`_build_module`, so recipes and model
    configuration can be inspected in environments without Anomalib installed.

    Args:
        model_name: Anomalib model name (e.g. ``"Padim"``, ``"Patchcore"``,
            ``"EfficientAd"``). Names are matched case-insensitively and ignore
            underscores/hyphens.
        label_info: Label metadata — accepts the same types as
            ``LightningModel``/``UltralyticsModel``: ``list[str]``, ``int``,
            ``LabelInfo``, or a ``dict`` produced by ``LabelInfo.as_dict()``.
        data_input_params: Optional preprocessing parameters. When omitted the
            wrapper uses Anomalib's export contract (resize to ``imgsz`` with
            identity mean/std on [0, 1] input; the embedded model applies
            Anomalib's ImageNet normalization). Accepts a ``DataInputParams``
            instance or a plain ``dict``.
        pretrained: Whether to request pretrained backbone weights from the
            Anomalib model constructor.
        imgsz: Square input size used for preprocessing and export metadata.
        model_kwargs: Extra constructor arguments forwarded to the Anomalib
            model class.
        extra_overrides: Extra engine/model overrides (kept for parity with
            the Ultralytics wrapper).
    """

    task: ClassVar[str] = "classification"
    metric_keys: ClassVar[dict[str, str]] = {}

    def __init__(
        self,
        model_name: str,
        label_info: LabelInfoTypes | dict[str, Any],
        data_input_params: DataInputParams | dict[str, Any] | None = None,
        *,
        pretrained: bool = True,
        imgsz: int = 256,
        model_kwargs: dict[str, Any] | None = None,
        extra_overrides: dict[str, Any] | None = None,
    ) -> None:
        if not model_name:
            msg = "model_name must be provided."
            raise ValueError(msg)
        if int(imgsz) <= 0:
            msg = f"imgsz must be positive, got {imgsz}"
            raise ValueError(msg)

        self.model_name = model_name
        self.capabilities: ModelCapabilities = get_capabilities(model_name)
        self.label_info = self._dispatch_label_info(label_info)
        self.pretrained = pretrained
        self.imgsz = int(imgsz)
        self.model_kwargs = copy.deepcopy(model_kwargs) if model_kwargs else {}
        self.extra_overrides = dict(extra_overrides or {})

        self._module: object | None = None
        self._export_args: dict[str, Any] = {}
        self._explicit_data_input_params = self._configure_preprocessing_params(data_input_params)

    @staticmethod
    def _dispatch_label_info(label_info: LabelInfoTypes | dict[str, Any]) -> LabelInfo:
        """Normalize label_info to a ``LabelInfo`` instance."""
        if isinstance(label_info, dict):
            info = dict(label_info)
            if "label_ids" not in info:
                info["label_ids"] = info["label_names"]
            return LabelInfo(**info)
        if isinstance(label_info, int):
            return LabelInfo.from_num_classes(num_classes=label_info)
        if isinstance(label_info, (list, tuple)) and all(isinstance(name, str) for name in label_info):
            names = list(label_info)
            return LabelInfo(
                label_names=names,
                label_groups=[names],
                label_ids=[str(i) for i in range(len(names))],
            )
        if isinstance(label_info, LabelInfo):
            if not hasattr(label_info, "label_ids"):
                label_info.label_ids = label_info.label_names
            return label_info
        raise TypeError(label_info)

    @property
    def learning_type(self) -> str:
        """Capability learning type (``"one_class"`` or ``"train"``)."""
        return self.capabilities.learning_type

    @property
    def is_fit_only(self) -> bool:
        """Whether the model is fitted in one pass instead of trained."""
        return self.capabilities.is_fit_only

    @property
    def normal_index(self) -> int:
        """Label index representing normal/good samples."""
        normal_index, _ = resolve_normal_anomaly_indices(self.label_info.label_names)
        return normal_index

    @property
    def anomaly_index(self) -> int:
        """Label index representing anomalous/defective samples."""
        _, anomaly_index = resolve_normal_anomaly_indices(self.label_info.label_names)
        return anomaly_index

    @property
    def _default_input_params(self) -> DataInputParams:
        return DataInputParams(
            input_size=(self.imgsz, self.imgsz),
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
            intensity_config=IntensityConfig(mode="scale_to_unit", storage_dtype="uint8"),
        )

    def _configure_preprocessing_params(
        self,
        preprocessing_params: DataInputParams | dict[str, Any] | None,
    ) -> DataInputParams | None:
        """Normalize an optional preprocessing-params argument."""
        if preprocessing_params is None:
            return None
        if isinstance(preprocessing_params, DataInputParams):
            return preprocessing_params
        if isinstance(preprocessing_params, dict):
            default = self._default_input_params
            intensity_cfg = preprocessing_params.get("intensity_config")
            if isinstance(intensity_cfg, dict):
                intensity_cfg = IntensityConfig(**intensity_cfg)
            if intensity_cfg is None:
                intensity_cfg = default.intensity_config
            input_size = preprocessing_params.get("input_size")
            if input_size is not None:
                input_size = (int(input_size[0]), int(input_size[1]))
            return DataInputParams(
                input_size=input_size or default.input_size,
                mean=preprocessing_params.get("mean") or default.mean,
                std=preprocessing_params.get("std") or default.std,
                intensity_config=intensity_cfg,
            )
        msg = f"data_input_params must be DataInputParams, dict, or None, got {type(preprocessing_params).__name__}"
        raise TypeError(msg)

    @property
    def data_input_params(self) -> DataInputParams:
        """Resolved data input parameters for export metadata."""
        if self._explicit_data_input_params is not None:
            return self._explicit_data_input_params
        return self._default_input_params

    def set_intensity_config(self, intensity_config: IntensityConfig) -> None:
        """Override the intensity config used for export metadata."""
        params = self.data_input_params
        self._explicit_data_input_params = DataInputParams(
            input_size=params.input_size,
            mean=params.mean,
            std=params.std,
            intensity_config=intensity_config,
        )

    @property
    def module(self) -> object:
        """Lazily build and return the underlying Anomalib module."""
        if self._module is None:
            self._module = self._build_module()
        return self._module

    def _build_constructor_kwargs(self, model_cls: type[Any], *, pretrained: bool | None = None) -> dict[str, Any]:
        """Build constructor kwargs shared by initial module creation and checkpoint loading."""
        kwargs = copy.deepcopy(self.model_kwargs)
        configure_pre_processor = getattr(model_cls, "configure_pre_processor", None)
        if callable(configure_pre_processor):
            preprocessor = configure_pre_processor((self.imgsz, self.imgsz))
        else:
            from anomalib.pre_processing import PreProcessor
            from torchvision.transforms.v2 import Compose, Normalize, Resize

            preprocessor = PreProcessor(
                transform=Compose(
                    [
                        Resize((self.imgsz, self.imgsz)),
                        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ]
                ),
            )

        parameters = inspect.signature(model_cls).parameters
        accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())
        if "pre_processor" in parameters or accepts_kwargs:
            kwargs.setdefault("pre_processor", preprocessor)

        requested_pretrained = self.pretrained if pretrained is None else pretrained
        if "pre_trained" in parameters or accepts_kwargs:
            if "pre_trained" not in kwargs and "pretrained" not in kwargs:
                kwargs["pre_trained"] = requested_pretrained
        elif "pretrained" in parameters and "pretrained" not in kwargs:
            kwargs["pretrained"] = requested_pretrained
        return kwargs

    def _build_module(self) -> object:
        """Instantiate the configured Anomalib model class."""
        model_cls = get_model_class(self.model_name)
        kwargs = self._build_constructor_kwargs(model_cls)
        logger.info(
            "Building Anomalib model: %s (learning_type=%s, fit_only=%s, imgsz=%d)",
            self.model_name,
            self.learning_type,
            self.is_fit_only,
            self.imgsz,
        )
        module = model_cls(**kwargs)
        self._ensure_validation_metrics(module)
        self._sanitize_classification_evaluator(module)
        return module

    def _sanitize_classification_evaluator(self, module: object) -> None:
        """Drop pixel/mask metrics from classification evaluators when no masks are available."""
        if self.task != "classification":
            return
        evaluator = getattr(module, "evaluator", None)
        if evaluator is None:
            return
        unavailable_fields = {"gt_mask", "pred_mask", "anomaly_map", "pred_label"}
        try:
            from torch.nn import ModuleList
        except ImportError:
            return
        for attribute in ("val_metrics", "test_metrics"):
            metrics = getattr(evaluator, attribute, None)
            if not metrics:
                continue
            filtered = []
            for metric in metrics:
                fields = getattr(metric, "fields", None)
                if isinstance(fields, (list, tuple, set)) and unavailable_fields.intersection(fields):
                    continue
                filtered.append(metric)
            try:
                setattr(evaluator, attribute, ModuleList(filtered))
            except (AttributeError, TypeError, ValueError):
                logger.debug("Could not filter %s for %s", attribute, type(module).__name__, exc_info=True)

    def _ensure_validation_metrics(self, module: object) -> None:
        """Expose validation metrics when a model's evaluator has no val metrics.

        Anomalib's default evaluator only configures test metrics. Geti's
        training progress/metrics CSV expects validation metrics per epoch, so
        add validation metrics when the evaluator has an empty ``val_metrics``
        list. Classification wrappers add image-level AUROC; native anomaly
        detection wrappers add image/pixel AUROC and F1. Models that already
        define validation metrics are left untouched.
        """
        evaluator = getattr(module, "evaluator", None)
        if evaluator is None or getattr(evaluator, "val_metrics", None):
            return
        try:
            from anomalib.metrics import AUROC
            from torch.nn import ModuleList
        except ImportError:
            logger.debug("Anomalib metrics unavailable; skipping default validation metric setup.")
            return
        if self.task == "anomaly_detection":
            metrics = [
                AUROC(fields=["pred_score", "gt_label"], prefix="image_", strict=False),
                AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
            ]
        else:
            metrics = [AUROC(fields=["pred_score", "gt_label"], prefix="image_", strict=False)]
        try:
            evaluator.val_metrics = ModuleList(metrics)
        except (AttributeError, TypeError, ValueError):
            logger.debug("Could not add default validation metric to %s", type(module).__name__, exc_info=True)

    def _load_from_checkpoint(self, path: Path) -> object:
        model_cls = get_model_class(self.model_name)
        logger.info("Loading Anomalib checkpoint: %s", path)
        kwargs = self._build_constructor_kwargs(model_cls, pretrained=False)
        module = model_cls.load_from_checkpoint(str(path), map_location="cpu", weights_only=False, **kwargs)
        self._ensure_validation_metrics(module)
        self._sanitize_classification_evaluator(module)
        return module

    def load_checkpoint(self, weights_path: PathLike) -> None:
        """Load an Anomalib checkpoint.

        ``.ckpt`` files (Lightning checkpoints) are loaded with
        ``ModelClass.load_from_checkpoint(..., map_location="cpu", weights_only=False)``.
        ``.pt`` files are handled best-effort: first as an Anomalib ``to_torch``
        artifact (``{"model": module}``), then as a Lightning checkpoint.

        Args:
            weights_path: Path to a checkpoint file.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
        """
        path = Path(weights_path)
        if not path.exists():
            msg = f"Checkpoint file not found: {path}"
            raise FileNotFoundError(msg)

        self._module = None
        if path.suffix == ".ckpt":
            self._module = self._load_from_checkpoint(path)
            return

        try:
            loaded = torch.load(str(path), map_location="cpu", weights_only=False)
        except (
            OSError,
            RuntimeError,
            ValueError,
            EOFError,
            TypeError,
            AttributeError,
            pickle.UnpicklingError,
        ) as exc:
            logger.debug("torch.load failed for %s (%s); trying Lightning checkpoint loader", path, exc)
            self._module = self._load_from_checkpoint(path)
            return

        if isinstance(loaded, dict):
            if "state_dict" in loaded and "hyper_parameters" in loaded:
                self._module = self._load_from_checkpoint(path)
                return
            module = loaded.get("model")
            if module is not None and hasattr(module, "forward"):
                logger.info("Loaded Anomalib torch artifact: %s", path)
                self._ensure_validation_metrics(module)
                self._sanitize_classification_evaluator(module)
                self._module = module
                return

        if hasattr(loaded, "forward"):
            logger.info("Loaded Anomalib module object: %s", path)
            self._ensure_validation_metrics(loaded)
            self._sanitize_classification_evaluator(loaded)
            self._module = loaded
            return

        logger.warning(
            "Unrecognized Anomalib .pt artifact at %s; falling back to Lightning checkpoint loading.",
            path,
        )
        self._module = self._load_from_checkpoint(path)

    def extract_thresholds(self, module: object | None = None) -> dict[str, float]:
        """Extract anomaly thresholds and normalization scale from the module.

        Reads post-processor buffers (``_image_threshold``, ``_pixel_threshold``,
        ``image_min``/``image_max``, ``pixel_min``/``pixel_max``) with safe
        defaults when a value is missing or non-finite.

        Args:
            module: Optional Anomalib module override. Defaults to ``self.module``.

        Returns:
            Dict with ``image_threshold``, ``pixel_threshold``,
            ``normalization_scale``, and min/max values as floats.
        """
        resolved_module = module if module is not None else self.module
        post_processor = getattr(resolved_module, "post_processor", None)

        def read_float(*attrs: str) -> float | None:
            for attr in attrs:
                for target in (post_processor, resolved_module):
                    if target is None or not hasattr(target, attr):
                        continue
                    try:
                        value = getattr(target, attr)
                        if isinstance(value, torch.Tensor):
                            if value.numel() != 1:
                                continue
                            value = value.detach().cpu().item()
                        number = float(value)
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        continue
                    if math.isfinite(number):
                        return number
            return None

        image_threshold = read_float("_image_threshold", "image_threshold")
        pixel_threshold = read_float("_pixel_threshold", "pixel_threshold")
        image_min = read_float("image_min")
        image_max = read_float("image_max")
        pixel_min = read_float("pixel_min")
        pixel_max = read_float("pixel_max")

        safe_image_threshold = image_threshold if image_threshold is not None else 0.5
        safe_pixel_threshold = pixel_threshold if pixel_threshold is not None else safe_image_threshold
        if image_min is not None and image_max is not None:
            scale = image_max - image_min
            normalization_scale = scale if math.isfinite(scale) and scale > 0 else 1.0
        else:
            normalization_scale = 1.0
        if pixel_min is not None and pixel_max is not None:
            pixel_scale = pixel_max - pixel_min
            pixel_normalization_scale = pixel_scale if math.isfinite(pixel_scale) and pixel_scale > 0 else 1.0
        else:
            pixel_normalization_scale = normalization_scale

        return {
            "image_threshold": safe_image_threshold,
            "pixel_threshold": safe_pixel_threshold,
            "normalization_scale": normalization_scale,
            "pixel_normalization_scale": pixel_normalization_scale,
            "image_min": image_min if image_min is not None else 0.0,
            "image_max": image_max if image_max is not None else 1.0,
            "pixel_min": pixel_min if pixel_min is not None else 0.0,
            "pixel_max": pixel_max if pixel_max is not None else 1.0,
        }

    def export(
        self,
        output_dir: Path,
        base_name: str,
        export_format: ExportFormat,
        precision: Precision = Precision.FP32,
        export_args: dict[str, Any] | None = None,
    ) -> Path:
        """Export this model to the specified output directory.

        Args:
            output_dir: Directory for saving the exported model.
            base_name: Base name for the exported model file.
            export_format: Format of the output model.
            precision: Precision of the output model.
            export_args: Optional export arguments (confidence_threshold) from
                the recipe to embed in model metadata.

        Returns:
            Path to the exported model file.
        """
        if export_args:
            self._export_args = dict(export_args)
        exporter = self._exporter
        module = cast("Any", self.module)
        if export_format == ExportFormat.OPENVINO:
            return exporter.to_openvino(module, output_dir, base_name, precision)
        if export_format == ExportFormat.ONNX:
            return exporter.to_onnx(module, output_dir, base_name, precision)
        msg = f"Unsupported export format: {export_format}"
        raise ValueError(msg)

    @property
    def _exporter(self) -> AnomalibModelExporter:
        """Build and return the model exporter."""
        from getitune.backend.anomalib.exporter import AnomalibModelExporter

        module = self.module
        thresholds = self.extract_thresholds(module)
        post_processor = getattr(module, "post_processor", None)
        outputs_normalized = bool(post_processor is not None and getattr(post_processor, "enable_normalization", True))
        return AnomalibModelExporter(
            task_level_export_parameters=self._export_parameters,
            data_input_params=self.data_input_params,
            anomalib_model_name=self.model_name,
            anomalib_learning_type=self.learning_type,
            anomalib_task=self.task,
            image_threshold=thresholds["image_threshold"],
            pixel_threshold=thresholds["pixel_threshold"],
            normalization_scale=thresholds["normalization_scale"],
            pixel_normalization_scale=thresholds["pixel_normalization_scale"],
            outputs_normalized=outputs_normalized,
            resize_mode="standard",
            pad_value=0,
            swap_rgb=False,
        )

    @property
    def _export_parameters(self) -> TaskLevelExportParameters:
        """Task-level export parameters for metadata embedding."""
        confidence_threshold = self._export_args.get("confidence_threshold")
        if confidence_threshold is None:
            confidence_threshold = 0.5
        return TaskLevelExportParameters(
            model_type="AnomalibClassification",
            model_name=self.model_name,
            task_type="classification",
            label_info=self.label_info,
            optimization_config={},
            confidence_threshold=float(confidence_threshold),
            multilabel=False,
            nms_execute=False,
        )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model_name={self.model_name!r}, "
            f"learning_type={self.learning_type!r}, "
            f"num_classes={self.label_info.num_classes}, "
            f"pretrained={self.pretrained})"
        )
