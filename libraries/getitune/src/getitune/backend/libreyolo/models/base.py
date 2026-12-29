# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Model wrappers for LibreYOLO models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from getitune.backend.lightning.models.base import DataInputParams
from getitune.config.data import IntensityConfig
from getitune.types.export import ExportFormat, TaskLevelExportParameters
from getitune.types.label import LabelInfo, LabelInfoTypes
from getitune.types.precision import Precision

if TYPE_CHECKING:
    from libreyolo.models.base.model import BaseModel

    from getitune.backend.libreyolo.exporter import LibreYOLOModelExporter
    from getitune.types import PathLike

logger = logging.getLogger(__name__)


class LibreYOLOModel:
    """Family-agnostic wrapper around a ``libreyolo`` model.

    The concrete LibreYOLO family is resolved by the library from the
    checkpoint metadata or model reference; task-specific wrappers configure
    export metadata, preprocessing defaults, and metric names.
    """

    libreyolo_task: ClassVar[str] = "detect"
    task_type: str = "detection"
    model_type: str = "LibreYOLODetection"
    metric_keys: ClassVar[dict[str, str]] = {}

    def __init__(
        self,
        model_name: str,
        label_info: LabelInfoTypes,
        data_input_params: DataInputParams | dict | None = None,
        *,
        pretrained: bool = True,
        imgsz: int | None = None,
        task: str | None = None,
        extra_overrides: dict[str, object] | None = None,
        export_nms: bool = False,
    ) -> None:
        self.model_name = model_name
        self.label_info = self._dispatch_label_info(label_info)
        self.pretrained = pretrained
        self.extra_overrides = extra_overrides or {}
        self.export_nms = export_nms
        self._task_override = task or self.libreyolo_task
        self._checkpoint_path: Path | None = None
        self._libre_model: BaseModel | None = None
        self._intensity_config: IntensityConfig | None = None
        self._export_args: dict[str, float] = {}

        if not self.model_name:
            msg = "model_name must be provided."
            raise ValueError(msg)

        if imgsz is not None:
            self.imgsz = int(imgsz)
        else:
            params = self._resolve_default_params()
            self.imgsz = int(params.input_size[0])

        self._explicit_data_input_params = self._configure_preprocessing_params(data_input_params)

    @staticmethod
    def _dispatch_label_info(label_info: LabelInfoTypes) -> LabelInfo:
        if isinstance(label_info, dict):
            if "label_ids" not in label_info:
                label_info["label_ids"] = label_info["label_names"]
            return LabelInfo(**label_info)
        if isinstance(label_info, int):
            return LabelInfo.from_num_classes(num_classes=label_info)
        if isinstance(label_info, (list, tuple)) and all(isinstance(name, str) for name in label_info):
            return LabelInfo(
                label_names=list(label_info),
                label_groups=[list(label_info)],
                label_ids=[str(i) for i in range(len(label_info))],
            )
        if isinstance(label_info, LabelInfo):
            if not hasattr(label_info, "label_ids"):
                label_info.label_ids = label_info.label_names
            return label_info
        raise TypeError(label_info)

    def _configure_preprocessing_params(
        self,
        preprocessing_params: DataInputParams | dict | None = None,
    ) -> DataInputParams | None:
        if preprocessing_params is None:
            return None
        if isinstance(preprocessing_params, dict):
            intensity_cfg = preprocessing_params.get("intensity_config")
            if isinstance(intensity_cfg, dict):
                intensity_cfg = IntensityConfig(**intensity_cfg)
            default = self._resolve_default_params()
            return DataInputParams(
                input_size=preprocessing_params.get("input_size") or default.input_size,
                mean=preprocessing_params.get("mean") or default.mean,
                std=preprocessing_params.get("std") or default.std,
                intensity_config=intensity_cfg if intensity_cfg is not None else default.intensity_config,
            )
        if isinstance(preprocessing_params, DataInputParams):
            return preprocessing_params
        return None

    @property
    def libre_model(self) -> BaseModel:
        """Lazily build and return the underlying LibreYOLO model instance."""
        if self._libre_model is None:
            self._libre_model = self._build_libre_model()
        return self._libre_model

    def _build_libre_model(self) -> BaseModel:
        from libreyolo import LibreYOLO

        source = str(self._checkpoint_path) if self._checkpoint_path is not None else self.model_name
        task = self._task_override
        logger.info("Building LibreYOLO model: %s (task=%s, pretrained=%s)", source, task, self.pretrained)

        if self._checkpoint_path is None and not self.pretrained and not Path(source).exists():
            from libreyolo.cli.config import get_model_class, resolve_model_name

            resolved = resolve_model_name(source)
            cls = None
            for family_cls in self._iter_model_classes():
                if family_cls.detect_size_from_filename(Path(resolved).name) is not None:
                    cls = family_cls
                    break
            if cls is None:
                cls = get_model_class(task)
            if cls is None or not hasattr(cls, "_from_scratch"):
                msg = (
                    f"Cannot build '{source}' from scratch. Provide a LibreYOLO checkpoint path or set "
                    "pretrained=True so LibreYOLO can resolve the model reference."
                )
                raise ValueError(msg)
            size = cls.detect_size_from_filename(Path(resolved).name) or "n"
            return cls._from_scratch(size=size, nb_classes=self.label_info.num_classes, task=task, device="cpu")

        return LibreYOLO(source, nb_classes=self.label_info.num_classes, device="cpu", task=task)

    @staticmethod
    def _iter_model_classes() -> list[type]:
        """Return registered LibreYOLO model family classes."""
        from libreyolo.models.base.model import BaseModel

        try:
            from libreyolo.models import try_ensure_rfdetr

            try_ensure_rfdetr()
        except Exception:
            logger.debug("LibreYOLO optional families are unavailable", exc_info=True)
        return list(object.__getattribute__(BaseModel, "_registry"))

    def load_checkpoint(self, weights_path: PathLike) -> None:
        """Load weights from a LibreYOLO checkpoint file."""
        path = Path(weights_path)
        if not path.exists():
            msg = f"Checkpoint file not found: {path}"
            raise FileNotFoundError(msg)
        logger.info("Loading LibreYOLO checkpoint from: %s", path)
        self._checkpoint_path = path
        self._libre_model = None

    def ensure_predict_ready(self) -> None:
        """No-op for LibreYOLO; prediction state is built lazily."""

    def export(
        self,
        output_dir: Path,
        base_name: str,
        export_format: ExportFormat,
        precision: Precision = Precision.FP32,
        export_args: dict[str, float] | None = None,
    ) -> Path:
        """Export the model in ONNX or OpenVINO format."""
        if export_args:
            self._export_args = export_args
        exporter = self._exporter
        if export_format == ExportFormat.OPENVINO:
            return exporter.to_openvino(self, output_dir, base_name, precision)
        if export_format == ExportFormat.ONNX:
            return exporter.to_onnx(self, output_dir, base_name, precision)
        msg = f"Unsupported export format: {export_format}"
        raise ValueError(msg)

    @property
    def _exporter(self) -> LibreYOLOModelExporter:
        """Build and return the model exporter."""
        from getitune.backend.libreyolo.exporter import LibreYOLOModelExporter

        return LibreYOLOModelExporter(
            task_level_export_parameters=self._export_parameters,
            data_input_params=self.data_input_params,
            resize_mode=self.resize_mode,
            pad_value=self.pad_value,
            swap_rgb=False,
            export_nms=self.export_nms,
            libre_model=self,
        )

    @property
    def resize_mode(self) -> Literal["crop", "standard", "fit_to_window", "fit_to_window_letterbox"]:
        """Resize mode embedded in export metadata."""
        if self.task_type == "classification":
            return "standard"
        try:
            pad = getattr(self.libre_model, "letterbox_pad", None)
        except Exception:
            pad = None
        if pad is None:
            pad = "topleft" if str(getattr(self, "model_name", "")).startswith("LibreYOLO9") else "center"
        if str(pad).lower() in ("topleft", "top_left", "top-left"):
            return "fit_to_window"
        return "fit_to_window_letterbox"

    @property
    def pad_value(self) -> int:
        """Padding value embedded in export metadata."""
        return 114

    @property
    def data_input_params(self) -> DataInputParams:
        """Resolved data input parameters for this model instance."""
        if self._explicit_data_input_params is not None:
            return self._explicit_data_input_params
        params = self._resolve_default_params()
        intensity_config = self._intensity_config if self._intensity_config is not None else params.intensity_config
        if params.input_size != (self.imgsz, self.imgsz) or intensity_config is not params.intensity_config:
            return DataInputParams(
                input_size=(self.imgsz, self.imgsz),
                mean=params.mean,
                std=params.std,
                intensity_config=intensity_config,
            )
        return params

    def set_intensity_config(self, intensity_config: IntensityConfig) -> None:
        """Set runtime intensity config propagated from a DataModule."""
        self._intensity_config = intensity_config

    def _resolve_default_params(self) -> DataInputParams:
        """Return the default DataInputParams for the current model name."""
        default = self._default_preprocessing_params
        if isinstance(default, dict):
            params = default.get(self.model_name)
            if params is None:
                params = next(iter(default.values()))
            return params
        return default

    @property
    def _default_preprocessing_params(self) -> DataInputParams | dict[str, DataInputParams]:
        """Default preprocessing parameters for LibreYOLO models."""
        return DataInputParams(
            input_size=(self.imgsz, self.imgsz),
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
            intensity_config=IntensityConfig(mode="scale_to_unit", storage_dtype="uint8"),
        )

    @property
    def _export_parameters(self) -> TaskLevelExportParameters:
        """Task-level export parameters for metadata embedding."""
        conf = self._export_args.get("confidence_threshold")
        iou = self._export_args.get("iou_threshold")
        if iou is None:
            override_iou = self.extra_overrides.get("iou", 0.5)
            iou = float(override_iou) if isinstance(override_iou, (int, float)) else 0.5
        return TaskLevelExportParameters(
            model_type=self.model_type,
            model_name=self.model_name,
            task_type=self.task_type,
            label_info=self.label_info,
            optimization_config=self._optimization_config,
            confidence_threshold=float(conf) if conf is not None else None,
            iou_threshold=float(iou),
            nms_execute=not self.export_nms,
            nms_max_predictions=300 if self.task_type in ("detection", "instance_segmentation") else None,
        )

    @property
    def _optimization_config(self) -> dict[str, object]:
        """NNCF PTQ configuration embedded in export metadata."""
        return {}

    @property
    def libre_metadata(self) -> dict[str, str]:
        """LibreYOLO-specific metadata to embed next to Geti metadata."""
        model = self.libre_model
        family = getattr(model, "FAMILY", "") or object.__getattribute__(model, "_get_model_name")()
        meta: dict[str, str] = {
            "libreyolo_family": str(family),
            "libreyolo_task": str(getattr(model, "task", self.libreyolo_task)),
        }
        size = getattr(model, "size", None)
        if size is not None:
            meta["libreyolo_size"] = str(size)
        for attr in ("crop_pct", "interpolation", "num_keypoints", "keypoint_dim"):
            value = getattr(model, attr, None)
            if value is not None:
                meta[f"libreyolo_{attr}"] = str(value)
        letterbox_pad = getattr(model, "letterbox_pad", None)
        if letterbox_pad is None and meta["libreyolo_family"].startswith("yolo9"):
            letterbox_pad = "topleft"
        if letterbox_pad is not None:
            meta["libreyolo_letterbox_pad"] = str(letterbox_pad)
        return meta

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model_name={self.model_name!r}, "
            f"task={self.libreyolo_task!r}, "
            f"num_classes={self.label_info.num_classes}, "
            f"pretrained={self.pretrained})"
        )
