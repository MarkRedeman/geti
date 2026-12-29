# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Exporter for Anomalib models with Geti classification metadata embedding."""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import onnx
import openvino

from getitune.backend.lightning.exporter.base import ModelExporter
from getitune.types.precision import Precision

if TYPE_CHECKING:
    from getitune.backend.lightning.models.base import DataInputParams
    from getitune.types.export import TaskLevelExportParameters

logger = logging.getLogger(__name__)


class _AnomalibExportable(Protocol):
    """Minimal protocol for Anomalib modules used during export."""

    def to_onnx(
        self,
        export_root: str | Path,
        model_file_name: str = "model",
        input_size: tuple[int, int] | None = None,
        **kwargs: object,
    ) -> Path:
        """Export the module to ONNX and return the produced path."""

    def to_openvino(
        self,
        export_root: str | Path,
        model_file_name: str = "model",
        input_size: tuple[int, int] | None = None,
        **kwargs: object,
    ) -> Path:
        """Export the module to OpenVINO IR and return the produced path."""


def _safe_float(value: float | int | str | None, default: float) -> float:
    try:
        number = float(value) if value is not None else default
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _float_to_string(value: float) -> str:
    return str(float(value))


class AnomalibModelExporter(ModelExporter):
    """Exporter for Anomalib modules.

    Delegates the raw graph export to Anomalib's ``to_onnx`` / ``to_openvino``
    and reuses :class:`ModelExporter` helpers to embed ModelAPI metadata and
    handle FP16 conversion.

    Args:
        task_level_export_parameters: Standard Geti export parameters.
        data_input_params: Preprocessing parameters embedded in metadata.
        anomalib_model_name: Anomalib model name (e.g. ``"Padim"``).
        anomalib_learning_type: Capability learning type (``"one_class"``/``"train"``).
        image_threshold: Raw image-level anomaly threshold.
        pixel_threshold: Raw pixel-level anomaly threshold.
        normalization_scale: Image score normalization scale (min-max range).
        pixel_normalization_scale: Pixel anomaly-map normalization scale (min-max range).
        anomalib_task: Anomalib task string (defaults to ``"classification"``).
        resize_mode: Resize strategy embedded in export metadata.
        pad_value: Padding value embedded in metadata.
        swap_rgb: Whether ModelAPI should swap BGR to RGB.
        output_names: Optional output tensor names.
        input_names: Optional input tensor names.
    """

    def __init__(
        self,
        task_level_export_parameters: TaskLevelExportParameters,
        data_input_params: DataInputParams,
        anomalib_model_name: str = "",
        anomalib_learning_type: str = "one_class",
        image_threshold: float = 0.5,
        pixel_threshold: float = 0.5,
        normalization_scale: float = 1.0,
        pixel_normalization_scale: float | None = None,
        anomalib_task: str = "classification",
        outputs_normalized: bool = True,
        resize_mode: Literal["crop", "standard", "fit_to_window", "fit_to_window_letterbox"] = "standard",
        pad_value: int = 0,
        swap_rgb: bool = False,
        output_names: list[str] | None = None,
        input_names: list[str] | None = None,
    ) -> None:
        super().__init__(
            task_level_export_parameters=task_level_export_parameters,
            data_input_params=data_input_params,
            resize_mode=resize_mode,
            pad_value=pad_value,
            swap_rgb=swap_rgb,
            output_names=output_names,
            input_names=input_names,
        )
        self.anomalib_model_name = anomalib_model_name
        self.anomalib_learning_type = anomalib_learning_type
        self.image_threshold = _safe_float(image_threshold, 0.5)
        self.pixel_threshold = _safe_float(pixel_threshold, 0.5)
        self.normalization_scale = _safe_float(normalization_scale, 1.0)
        if self.normalization_scale <= 0:
            self.normalization_scale = 1.0
        self.pixel_normalization_scale = _safe_float(
            pixel_normalization_scale if pixel_normalization_scale is not None else self.normalization_scale,
            self.normalization_scale,
        )
        if self.pixel_normalization_scale <= 0:
            self.pixel_normalization_scale = 1.0
        self.anomalib_task = anomalib_task
        self.outputs_normalized = bool(outputs_normalized)

    @property
    def metadata(self) -> dict[tuple[str, str], str]:
        """Standard Geti metadata plus Anomalib anomaly metadata keys."""
        metadata = dict(super().metadata)
        metadata.update(
            {
                ("model_info", "anomalib_model_name"): str(self.anomalib_model_name),
                ("model_info", "anomalib_learning_type"): str(self.anomalib_learning_type),
                ("model_info", "anomalib_image_threshold"): _float_to_string(self.image_threshold),
                ("model_info", "anomalib_pixel_threshold"): _float_to_string(self.pixel_threshold),
                ("model_info", "anomalib_normalization_scale"): _float_to_string(self.normalization_scale),
                ("model_info", "anomalib_pixel_normalization_scale"): _float_to_string(self.pixel_normalization_scale),
                ("model_info", "anomalib_task"): str(self.anomalib_task),
                ("model_info", "anomalib_outputs_normalized"): str(self.outputs_normalized),
            }
        )
        return metadata

    @property
    def _input_size(self) -> tuple[int, int]:
        input_size = self.data_input_params.input_size
        if input_size is None:
            return (256, 256)
        return (int(input_size[0]), int(input_size[1]))

    @staticmethod
    def _find_artifact(root: Path, suffix: str) -> Path | None:
        matches = sorted(root.rglob(f"*{suffix}"))
        return matches[0] if matches else None

    def to_onnx(
        self,
        model: object,
        output_dir: Path,
        base_model_name: str = "exported_model",
        precision: Precision = Precision.FP32,
        embed_metadata: bool = True,
    ) -> Path:
        """Export an Anomalib module to ONNX and embed Geti metadata."""
        exportable = cast("_AnomalibExportable", model)
        input_size = self._input_size
        with tempfile.TemporaryDirectory(prefix="getitune-anomalib-onnx-") as tmp:
            tmp_dir = Path(tmp)
            raw_result = exportable.to_onnx(tmp_dir, model_file_name="raw", input_size=input_size)
            raw_path = Path(raw_result) if raw_result is not None else self._find_artifact(tmp_dir, ".onnx")
            if raw_path is None or not raw_path.exists():
                raw_path = self._find_artifact(tmp_dir, ".onnx")
            if raw_path is None or not raw_path.exists():
                msg = f"Anomalib ONNX export did not produce an .onnx file in {tmp_dir}"
                raise FileNotFoundError(msg)

            onnx_model = onnx.load(str(raw_path))
            onnx_model = self._postprocess_onnx_model(onnx_model, embed_metadata, precision)

            output_dir.mkdir(parents=True, exist_ok=True)
            save_path = output_dir / f"{base_model_name}.onnx"
            onnx.save(onnx_model, str(save_path))
            logger.info("Anomalib ONNX export done -> %s", save_path)
            return save_path

    def to_openvino(
        self,
        model: object,
        output_dir: Path,
        base_model_name: str = "exported_model",
        precision: Precision = Precision.FP32,
    ) -> Path:
        """Export an Anomalib module to OpenVINO IR and embed Geti metadata."""
        exportable = cast("_AnomalibExportable", model)
        input_size = self._input_size
        with tempfile.TemporaryDirectory(prefix="getitune-anomalib-ov-") as tmp:
            tmp_dir = Path(tmp)
            raw_xml: Path | None = None
            try:
                raw_result = exportable.to_openvino(tmp_dir, model_file_name="raw", input_size=input_size)
            except (AttributeError, NotImplementedError):
                raw_result = None
            if raw_result is not None:
                candidate = Path(raw_result)
                if candidate.is_file() and candidate.suffix == ".xml":
                    raw_xml = candidate
            if raw_xml is None:
                raw_xml = self._find_artifact(tmp_dir, ".xml")

            if raw_xml is not None and raw_xml.exists():
                ov_model = openvino.Core().read_model(str(raw_xml))
            else:
                onnx_root = tmp_dir / "onnx_fallback"
                raw_result = exportable.to_onnx(onnx_root, model_file_name="raw", input_size=input_size)
                raw_onnx = Path(raw_result) if raw_result is not None else self._find_artifact(tmp_dir, ".onnx")
                if raw_onnx is None or not raw_onnx.exists():
                    raw_onnx = self._find_artifact(tmp_dir, ".onnx")
                if raw_onnx is None or not raw_onnx.exists():
                    msg = f"Anomalib export did not produce an .xml or .onnx file in {tmp_dir}"
                    raise FileNotFoundError(msg)
                ov_model = openvino.convert_model(str(raw_onnx))

            ov_model = self._postprocess_openvino_model(ov_model)

            output_dir.mkdir(parents=True, exist_ok=True)
            save_path = output_dir / f"{base_model_name}.xml"
            openvino.save_model(
                ov_model,
                str(save_path),
                compress_to_fp16=(precision == Precision.FP16),
            )
            logger.info("Anomalib OpenVINO export done -> %s", save_path)
            return save_path


__all__ = ["AnomalibModelExporter"]
