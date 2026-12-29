# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Class-based exporter for LibreYOLO models."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import onnx
import openvino

from getitune.backend.lightning.exporter.base import ModelExporter
from getitune.types.export import TaskLevelExportParameters
from getitune.types.precision import Precision

if TYPE_CHECKING:
    from getitune.backend.libreyolo.models.base import LibreYOLOModel
    from getitune.backend.lightning.models.base import DataInputParams

logger = logging.getLogger(__name__)


class LibreYOLOModelExporter(ModelExporter):
    """Exporter for LibreYOLO models.

    Delegates the family-specific graph conversion to ``libreyolo`` and then
    applies getitune's metadata embedding and FP16-compression pipeline so the
    exported artifact is consumable by Model API and ``OVEngine``.
    """

    def __init__(
        self,
        task_level_export_parameters: TaskLevelExportParameters,
        data_input_params: DataInputParams,
        resize_mode: Literal["crop", "standard", "fit_to_window", "fit_to_window_letterbox"] = (
            "fit_to_window_letterbox"
        ),
        pad_value: int = 114,
        swap_rgb: bool = False,
        output_names: list[str] | None = None,
        input_names: list[str] | None = None,
        export_nms: bool = False,
        libre_model: LibreYOLOModel | None = None,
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
        self.export_nms = export_nms
        self.libre_model = libre_model

    def _extend_model_metadata(self, metadata: dict[tuple[str, str], str]) -> dict[tuple[str, str], str]:
        extended = super()._extend_model_metadata(metadata)
        if self.libre_model is not None:
            for key, value in self.libre_model.libre_metadata.items():
                extended[("model_info", key)] = str(value)
        if self.export_nms:
            extended[("model_info", "libreyolo_embedded_nms")] = "True"
        return extended

    def _export_onnx_fp32(self, model: LibreYOLOModel, raw_onnx: Path) -> Path:
        imgsz = model.data_input_params.input_size[0]
        export_kwargs: dict[str, Any] = {
            "format": "onnx",
            "imgsz": imgsz,
            "half": False,
            "dynamic": False,
            "batch": 1,
            "simplify": True,
            "output_path": str(raw_onnx),
        }
        if self.export_nms:
            export_kwargs["nms"] = True
        logger.info("Exporting LibreYOLO %s to ONNX: %s", model.model_name, raw_onnx)
        result = model.libre_model.export(**export_kwargs)
        result_path = Path(str(result))
        if result_path.resolve() != raw_onnx.resolve():
            if raw_onnx.exists():
                raw_onnx.unlink()
            if result_path.is_file():
                shutil.move(str(result_path), str(raw_onnx))
            else:
                msg = f"LibreYOLO ONNX export did not produce the expected file: {result_path}"
                raise FileNotFoundError(msg)
        return raw_onnx

    def to_onnx(  # pyrefly: ignore[bad-override]
        self,
        model: LibreYOLOModel,
        output_dir: Path,
        base_model_name: str = "exported_model",
        precision: Precision = Precision.FP32,
        embed_metadata: bool = True,
    ) -> Path:
        """Export the model to ONNX with getitune metadata."""
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_onnx = output_dir / f".{base_model_name}_raw.onnx"
        self._export_onnx_fp32(model, raw_onnx)
        try:
            onnx_model = onnx.load(str(raw_onnx))
            onnx_model = self._postprocess_onnx_model(onnx_model, embed_metadata, precision)
            save_path = output_dir / f"{base_model_name}.onnx"
            onnx.save(onnx_model, str(save_path))
        finally:
            raw_onnx.unlink(missing_ok=True)
        logger.info("LibreYOLO ONNX export done -> %s", save_path)
        return save_path

    def to_openvino(  # pyrefly: ignore[bad-override]
        self,
        model: LibreYOLOModel,
        output_dir: Path,
        base_model_name: str = "exported_model",
        precision: Precision = Precision.FP32,
    ) -> Path:
        """Export the model to OpenVINO IR with getitune metadata."""
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_onnx = output_dir / f".{base_model_name}_raw.onnx"
        self._export_onnx_fp32(model, raw_onnx)
        try:
            ov_model = openvino.convert_model(str(raw_onnx))
            ov_model = self._postprocess_openvino_model(ov_model)
            save_path = output_dir / f"{base_model_name}.xml"
            openvino.save_model(ov_model, str(save_path), compress_to_fp16=(precision == Precision.FP16))
        finally:
            raw_onnx.unlink(missing_ok=True)
        logger.info("LibreYOLO OpenVINO export done -> %s", save_path)
        return save_path
