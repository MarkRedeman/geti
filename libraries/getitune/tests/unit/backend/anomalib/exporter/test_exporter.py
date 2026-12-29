# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Anomalib model exporter."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import onnx
import openvino
import pytest
from onnx import TensorProto, helper

from getitune.backend.anomalib.exporter import AnomalibModelExporter
from getitune.backend.lightning.models.base import DataInputParams
from getitune.config.data import IntensityConfig
from getitune.types.export import TaskLevelExportParameters
from getitune.types.label import LabelInfo
from getitune.types.precision import Precision


def _label_info() -> LabelInfo:
    return LabelInfo(
        label_names=["Normal", "Anomaly"],
        label_ids=["0", "1"],
        label_groups=[["Normal", "Anomaly"]],
    )


def _data_input_params(imgsz: int = 256) -> DataInputParams:
    return DataInputParams(
        input_size=(imgsz, imgsz),
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        intensity_config=IntensityConfig(mode="scale_to_unit", storage_dtype="uint8"),
    )


def _export_parameters() -> TaskLevelExportParameters:
    return TaskLevelExportParameters(
        model_type="AnomalibClassification",
        model_name="Padim",
        task_type="classification",
        label_info=_label_info(),
        optimization_config={},
        confidence_threshold=0.5,
        multilabel=False,
        nms_execute=False,
    )


def _make_exporter(
    *,
    task_level_export_parameters: TaskLevelExportParameters | None = None,
    data_input_params: DataInputParams | None = None,
    anomalib_model_name: str = "Padim",
    anomalib_learning_type: str = "one_class",
    image_threshold: float = 0.7,
    pixel_threshold: float = 0.6,
    normalization_scale: float = 2.5,
    anomalib_task: str = "classification",
) -> AnomalibModelExporter:
    return AnomalibModelExporter(
        task_level_export_parameters=task_level_export_parameters or _export_parameters(),
        data_input_params=data_input_params or _data_input_params(),
        anomalib_model_name=anomalib_model_name,
        anomalib_learning_type=anomalib_learning_type,
        image_threshold=image_threshold,
        pixel_threshold=pixel_threshold,
        normalization_scale=normalization_scale,
        anomalib_task=anomalib_task,
    )


def _write_tiny_onnx(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 4, 4])
    weight = helper.make_tensor("weight", TensorProto.FLOAT, [1, 3, 1, 1], [1.0, 2.0, 3.0])
    node = helper.make_node("Add", ["input", "weight"], ["output"])
    graph = helper.make_graph([node], "tiny_anomalib", [input_info], [output_info], [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


class FakeAnomalibModule:
    def to_onnx(
        self,
        export_root: str | Path,
        model_file_name: str = "model",
        input_size: tuple[int, int] | None = None,
        **kwargs: object,
    ) -> Path:
        del input_size, kwargs
        return _write_tiny_onnx(Path(export_root) / "weights" / "onnx" / f"{model_file_name}.onnx")

    def to_openvino(
        self,
        export_root: str | Path,
        model_file_name: str = "model",
        input_size: tuple[int, int] | None = None,
        **kwargs: object,
    ) -> Path:
        del input_size, kwargs
        root = Path(export_root)
        raw_onnx = _write_tiny_onnx(root / "weights" / "onnx" / f"{model_file_name}.onnx")
        raw_xml = root / "weights" / "openvino" / f"{model_file_name}.xml"
        raw_xml.parent.mkdir(parents=True, exist_ok=True)
        ov_model = openvino.convert_model(str(raw_onnx))
        openvino.save_model(ov_model, str(raw_xml), compress_to_fp16=False)
        return raw_xml


class TestAnomalibModelExporterMetadata:
    def test_metadata_includes_standard_and_anomalib_keys(self) -> None:
        metadata = _make_exporter().metadata
        assert metadata[("model_info", "model_type")] == "AnomalibClassification"
        assert metadata[("model_info", "task_type")] == "classification"
        assert metadata[("model_info", "labels")] == "Normal Anomaly"
        assert metadata[("model_info", "confidence_threshold")] == "0.5"
        assert metadata[("model_info", "multilabel")] == "False"
        assert metadata[("model_info", "nms_execute")] == "False"
        assert metadata[("model_info", "anomalib_model_name")] == "Padim"
        assert metadata[("model_info", "anomalib_learning_type")] == "one_class"
        assert metadata[("model_info", "anomalib_image_threshold")] == "0.7"
        assert metadata[("model_info", "anomalib_pixel_threshold")] == "0.6"
        assert metadata[("model_info", "anomalib_normalization_scale")] == "2.5"
        assert metadata[("model_info", "anomalib_pixel_normalization_scale")] == "2.5"
        assert metadata[("model_info", "anomalib_task")] == "classification"
        assert metadata[("model_info", "anomalib_outputs_normalized")] == "True"
        assert all(isinstance(value, str) for value in metadata.values())

    def test_extended_metadata_includes_preprocessing_contract(self) -> None:
        exporter = _make_exporter()
        extended = exporter._extend_model_metadata(exporter.metadata)
        assert extended[("model_info", "mean_values")] == "0.0 0.0 0.0"
        assert extended[("model_info", "scale_values")] == "1.0 1.0 1.0"
        assert extended[("model_info", "resize_type")] == "standard"
        assert extended[("model_info", "pad_value")] == "0"
        assert extended[("model_info", "reverse_input_channels")] == "False"
        assert extended[("model_info", "input_dtype")] == "u8"
        assert extended[("model_info", "intensity_mode")] == "scale_to_unit"
        assert extended[("model_info", "anomalib_image_threshold")] == "0.7"

    def test_pixel_normalization_scale_metadata(self) -> None:
        exporter = AnomalibModelExporter(
            task_level_export_parameters=_export_parameters(),
            data_input_params=_data_input_params(),
            normalization_scale=2.5,
            pixel_normalization_scale=0.75,
        )
        assert exporter.metadata[("model_info", "anomalib_normalization_scale")] == "2.5"
        assert exporter.metadata[("model_info", "anomalib_pixel_normalization_scale")] == "0.75"

    def test_nan_thresholds_are_sanitized(self) -> None:
        exporter = _make_exporter(image_threshold=float("nan"), normalization_scale=float("nan"))
        metadata = exporter.metadata
        assert metadata[("model_info", "anomalib_image_threshold")] == "0.5"
        assert metadata[("model_info", "anomalib_normalization_scale")] == "1.0"

    def test_native_anomaly_metadata_uses_anomaly_task_and_model_type(self) -> None:
        params = TaskLevelExportParameters(
            model_type="AnomalibAnomalyDetection",
            model_name="Padim",
            task_type="anomaly_detection",
            label_info=_label_info(),
            optimization_config={},
            confidence_threshold=None,
            multilabel=None,
            nms_execute=False,
        )
        exporter = _make_exporter(
            task_level_export_parameters=params,
            anomalib_task="anomaly_detection",
        )
        metadata = exporter.metadata
        assert metadata[("model_info", "model_type")] == "AnomalibAnomalyDetection"
        assert metadata[("model_info", "task_type")] == "anomaly_detection"
        assert metadata[("model_info", "anomalib_task")] == "anomaly_detection"
        assert metadata[("model_info", "anomalib_model_name")] == "Padim"
        assert metadata[("model_info", "anomalib_learning_type")] == "one_class"
        assert metadata[("model_info", "anomalib_image_threshold")] == "0.7"
        assert metadata[("model_info", "anomalib_pixel_threshold")] == "0.6"
        assert metadata[("model_info", "anomalib_normalization_scale")] == "2.5"
        assert metadata[("model_info", "anomalib_pixel_normalization_scale")] == "2.5"
        assert metadata[("model_info", "anomalib_outputs_normalized")] == "True"
        assert metadata[("model_info", "nms_execute")] == "False"
        assert ("model_info", "confidence_threshold") not in metadata
        assert all(isinstance(value, str) for value in metadata.values())


class TestAnomalibModelExporterOnnx:
    def test_to_onnx_fp32_embeds_metadata(self, tmp_path: Path) -> None:
        exporter = _make_exporter()
        output = exporter.to_onnx(FakeAnomalibModule(), tmp_path / "out", "exported_model", Precision.FP32)
        assert output == tmp_path / "out" / "exported_model.onnx"
        assert not (output.parent / "metadata.yaml").exists()

        model = onnx.load(str(output))
        meta = {prop.key: prop.value for prop in model.metadata_props}
        assert meta["model_info model_type"] == "AnomalibClassification"
        assert meta["model_info anomalib_model_name"] == "Padim"
        assert meta["model_info anomalib_learning_type"] == "one_class"
        assert meta["model_info anomalib_image_threshold"] == "0.7"
        assert meta["model_info anomalib_pixel_threshold"] == "0.6"
        assert meta["model_info anomalib_normalization_scale"] == "2.5"
        assert meta["model_info anomalib_task"] == "classification"
        assert meta["model_info mean_values"] == "0.0 0.0 0.0"
        assert meta["model_info scale_values"] == "1.0 1.0 1.0"
        assert meta["model_info input_dtype"] == "u8"
        assert meta["model_info intensity_mode"] == "scale_to_unit"
        assert meta["model_info resize_type"] == "standard"

    def test_to_onnx_fp16_converts_weights(self, tmp_path: Path) -> None:
        exporter = _make_exporter()
        fp32_path = exporter.to_onnx(FakeAnomalibModule(), tmp_path / "fp32", "model", Precision.FP32)
        fp16_path = exporter.to_onnx(FakeAnomalibModule(), tmp_path / "fp16", "model", Precision.FP16)
        fp32_model = onnx.load(str(fp32_path))
        fp16_model = onnx.load(str(fp16_path))
        fp32_weight = next(init for init in fp32_model.graph.initializer if init.name == "weight")
        fp16_weight = next(init for init in fp16_model.graph.initializer if init.name == "weight")
        assert fp32_weight.data_type == TensorProto.FLOAT
        assert fp16_weight.data_type == TensorProto.FLOAT16
        meta = {prop.key: prop.value for prop in fp16_model.metadata_props}
        assert meta["model_info anomalib_image_threshold"] == "0.7"


class TestAnomalibModelExporterOpenvino:
    @pytest.mark.parametrize(
        ("precision", "expected_fp16"),
        [(Precision.FP32, False), (Precision.FP16, True)],
    )
    def test_to_openvino_embeds_metadata_and_precision(
        self,
        tmp_path: Path,
        precision: Precision,
        expected_fp16: bool,
    ) -> None:
        exporter = _make_exporter()
        output_dir = tmp_path / "out"
        save_path = output_dir / "exported_model.xml"

        real_save_model = openvino.save_model

        def recording_save_model(model: object, path: str, **kwargs: object) -> None:
            real_save_model(model, path, **kwargs)

        with patch("openvino.save_model", side_effect=recording_save_model) as mock_save:
            output = exporter.to_openvino(FakeAnomalibModule(), output_dir, "exported_model", precision)

        assert output == save_path
        assert save_path.exists()
        assert not (output_dir / "metadata.yaml").exists()
        assert (output_dir / "exported_model.bin").exists()

        final_calls = [call for call in mock_save.call_args_list if Path(call.args[1]) == save_path]
        assert final_calls
        assert final_calls[-1].kwargs["compress_to_fp16"] is expected_fp16

        ov_model = openvino.Core().read_model(str(save_path))

        def read_rt_info(key: list[str]) -> str:
            value = ov_model.get_rt_info(key)
            if hasattr(value, "astype"):
                value = value.astype(str)
            return str(value)

        assert read_rt_info(["model_info", "anomalib_model_name"]) == "Padim"
        assert read_rt_info(["model_info", "anomalib_learning_type"]) == "one_class"
        assert read_rt_info(["model_info", "anomalib_image_threshold"]) == "0.7"
        assert read_rt_info(["model_info", "anomalib_pixel_threshold"]) == "0.6"
        assert read_rt_info(["model_info", "anomalib_normalization_scale"]) == "2.5"
        assert read_rt_info(["model_info", "anomalib_task"]) == "classification"
        assert read_rt_info(["model_info", "input_dtype"]) == "u8"
        assert read_rt_info(["model_info", "intensity_mode"]) == "scale_to_unit"

    def test_to_openvino_falls_back_to_onnx_conversion(self, tmp_path: Path) -> None:
        class OnnxOnlyModule(FakeAnomalibModule):
            def to_openvino(self, *args: object, **kwargs: object) -> Path:
                del args, kwargs
                raise NotImplementedError

        exporter = _make_exporter()
        output = exporter.to_openvino(OnnxOnlyModule(), tmp_path / "out", "exported_model", Precision.FP32)
        assert output.exists()
        ov_model = openvino.Core().read_model(str(output))
        value = ov_model.get_rt_info(["model_info", "anomalib_image_threshold"])
        if hasattr(value, "astype"):
            value = value.astype(str)
        assert str(value) == "0.7"
