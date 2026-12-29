# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import pytest

from getitune.backend.libreyolo.models import (
    LibreYOLOClassificationModel,
    LibreYOLODetectionModel,
    LibreYOLOInstSegModel,
    LibreYOLOSemanticSegmentationModel,
)
from getitune.types.export import ExportFormat, TaskLevelExportParameters
from getitune.types.label import LabelInfo
from getitune.types.precision import Precision


def _label_info() -> LabelInfo:
    return LabelInfo(label_names=["cat", "dog"], label_groups=[["cat", "dog"]], label_ids=["0", "1"])


@pytest.fixture(scope="module")
def libro_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from libreyolo import LibreYOLO26

    root = tmp_path_factory.mktemp("libreyolo-ckpt")
    model = LibreYOLO26._from_scratch(size="n", nb_classes=2, task="detect", device="cpu")
    model.names = {0: "cat", 1: "dog"}
    path = root / "LibreYOLO26n.pt"
    model.save(str(path))
    return path


def test_detection_wrapper_metadata_and_export_parameters(libro_checkpoint: Path) -> None:
    model = LibreYOLODetectionModel(str(libro_checkpoint), _label_info(), pretrained=False, imgsz=640)
    assert model.task_type == "detection"
    assert model.model_type == "LibreYOLODetection"
    assert model.libre_metadata["libreyolo_family"] == "libreyolo26"
    assert model.libre_metadata["libreyolo_task"] == "detect"
    params: TaskLevelExportParameters = model._export_parameters
    assert params.task_type == "detection"
    assert params.nms_execute is True
    assert params.iou_threshold == 0.5
    assert params.nms_max_predictions == 300


def test_instance_segmentation_wrapper_metadata_and_export(tmp_path: Path) -> None:
    from libreyolo import LibreYOLO26

    scratch = LibreYOLO26._from_scratch(size="n", nb_classes=2, task="segment", device="cpu")
    scratch.names = {0: "cat", 1: "dog"}
    ckpt = tmp_path / "LibreYOLO26n-seg.pt"
    scratch.save(str(ckpt))

    model = LibreYOLOInstSegModel(str(ckpt), _label_info(), pretrained=False, imgsz=640)
    assert model.task_type == "instance_segmentation"
    assert model.model_type == "LibreYOLOInstanceSegmentation"
    assert model.libre_metadata["libreyolo_task"] == "segment"
    assert model.libre_metadata["libreyolo_size"] == "n"
    params = model._export_parameters
    assert params.task_type == "instance_segmentation"
    assert params.nms_execute is True

    onnx_path = model.export(tmp_path, "exported_model", ExportFormat.ONNX, Precision.FP32)
    import onnx

    meta = {prop.key: prop.value for prop in onnx.load(str(onnx_path)).metadata_props}
    assert meta["model_info model_type"] == "LibreYOLOInstanceSegmentation"
    assert meta["model_info task_type"] == "instance_segmentation"
    assert meta["model_info libreyolo_size"] == "n"


def test_semantic_wrapper_metadata_and_export(tmp_path: Path) -> None:
    from libreyolo.models.segformer.model import LibreSegformer

    scratch = LibreSegformer._from_scratch(size="b0", nb_classes=3, task="semantic", device="cpu")
    ckpt = tmp_path / "LibreSegformerb0-sem.pt"
    scratch.save(str(ckpt))

    model = LibreYOLOSemanticSegmentationModel(str(ckpt), 3, pretrained=False, imgsz=512)
    assert model.task_type == "segmentation"
    assert model.model_type == "LibreYOLOSemanticSegmentation"
    assert model.resize_mode == "fit_to_window"
    assert model.libre_metadata["libreyolo_family"] == "segformer"

    onnx_path = model.export(tmp_path, "exported_model", ExportFormat.ONNX, Precision.FP32)
    import onnx

    meta = {prop.key: prop.value for prop in onnx.load(str(onnx_path)).metadata_props}
    assert meta["model_info model_type"] == "LibreYOLOSemanticSegmentation"
    assert meta["model_info task_type"] == "segmentation"
    assert meta["model_info libreyolo_family"] == "segformer"


def test_classification_wrapper_metadata() -> None:
    model = LibreYOLOClassificationModel("LibreYOLO26n-cls.pt", _label_info(), pretrained=False)
    assert model.task_type == "classification"
    assert model.model_type == "LibreYOLOClassification"
    assert model.resize_mode == "standard"
    assert model.imgsz == 224


def test_exporter_embeds_geti_and_libreyolo_metadata(libro_checkpoint: Path, tmp_path: Path) -> None:
    import onnx
    import openvino

    model = LibreYOLODetectionModel(str(libro_checkpoint), _label_info(), pretrained=False, imgsz=640)
    onnx_path = model.export(tmp_path, "exported_model", ExportFormat.ONNX, Precision.FP32)
    assert onnx_path == tmp_path / "exported_model.onnx"
    assert onnx_path.exists()
    onnx_model = onnx.load(str(onnx_path))
    meta = {prop.key: prop.value for prop in onnx_model.metadata_props}
    assert meta["model_info model_type"] == "LibreYOLODetection"
    assert meta["model_info task_type"] == "detection"
    assert meta["model_info libreyolo_family"] == "libreyolo26"
    assert meta["model_info libreyolo_task"] == "detect"
    assert "model_info label_info" in meta

    xml_path = model.export(tmp_path, "exported_model", ExportFormat.OPENVINO, Precision.FP16)
    assert xml_path == tmp_path / "exported_model.xml"
    assert xml_path.exists()
    ov_model = openvino.Core().read_model(str(xml_path))
    assert ov_model.get_rt_info(["model_info", "model_type"]).value == "LibreYOLODetection"
    assert ov_model.get_rt_info(["model_info", "libreyolo_family"]).value == "libreyolo26"
    assert ov_model.get_rt_info(["model_info", "label_info"]).value
