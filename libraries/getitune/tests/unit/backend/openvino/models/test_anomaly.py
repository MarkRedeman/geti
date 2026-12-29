# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OVAnomalyDetectionModel conversion, metric inputs, and task derivation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import torch
from model_api.models.result import AnomalyResult, Result
from onnx import TensorProto, helper
from torchvision import tv_tensors

from getitune.backend.openvino.engine import OVEngine
from getitune.backend.openvino.models import OVAnomalyDetectionModel
from getitune.data.entity.base import ImageInfo
from getitune.data.entity.sample import PredictionBatch, SampleBatch
from getitune.metrics import AnomalyDetectionMetricCallable
from getitune.types.label import LabelInfo
from getitune.types.task import TaskType


def _result(
    pred_score: float,
    pred_label: str | None,
    pred_mask: np.ndarray | None,
    anomaly_map: np.ndarray | None = None,
    saliency_map: np.ndarray | None = None,
    feature_vector: np.ndarray | None = None,
) -> Result:
    result = AnomalyResult(
        anomaly_map=anomaly_map,
        pred_boxes=None,
        pred_label=pred_label,
        pred_mask=pred_mask,
        pred_score=pred_score,
    )
    result_any = cast("Any", result)
    if saliency_map is not None:
        result_any.saliency_map = saliency_map
    if feature_vector is not None:
        result_any.feature_vector = feature_vector
    return result


def _image_info(index: int) -> ImageInfo:
    return ImageInfo._wrap(
        dummy_tensor=torch.empty(0),
        img_idx=index,
        img_shape=(8, 8),
        ori_shape=(8, 8),
    )


def _label_info(labels: list[str] | None = None) -> LabelInfo:
    names = labels or ["Normal", "Anomaly"]
    return LabelInfo(label_names=names, label_groups=[names], label_ids=[str(i) for i in range(len(names))])


def _model(labels: list[str] | None = None) -> OVAnomalyDetectionModel:
    model = OVAnomalyDetectionModel.__new__(OVAnomalyDetectionModel)
    model._label_info = _label_info(labels)
    model._task = TaskType.ANOMALY_DETECTION
    return model


def _inputs(batch_size: int = 2, with_masks: bool = True) -> SampleBatch:
    return SampleBatch(
        images=torch.zeros(batch_size, 3, 8, 8),
        imgs_info=[_image_info(i) for i in range(batch_size)],
        labels=[torch.tensor(0), torch.tensor(1)],
        masks=(
            [
                tv_tensors.Mask(torch.zeros(1, 8, 8, dtype=torch.uint8)),
                tv_tensors.Mask(torch.ones(1, 8, 8, dtype=torch.uint8)),
            ]
            if with_masks
            else None
        ),
    )


class TestOVAnomalyDetectionModel:
    def test_defaults_and_task_assignment(self, mocker) -> None:
        captured: dict = {}

        def fake_init(self, **kwargs) -> None:
            captured.update(kwargs)
            self._label_info = _label_info()
            self._task = None

        mocker.patch("getitune.backend.openvino.models.base.OVModel.__init__", fake_init)
        model = OVAnomalyDetectionModel(model_path="dummy.xml")

        assert captured["model_type"] == "AnomalibAnomalyDetection"
        assert captured["metric"] is AnomalyDetectionMetricCallable
        assert model.task == TaskType.ANOMALY_DETECTION

    def test_customize_outputs_maps_scores_labels_and_masks(self) -> None:
        model = _model()
        outputs = [
            _result(0.1, "Normal", np.zeros((8, 8), dtype=np.uint8), np.zeros((8, 8), dtype=np.uint8)),
            _result(0.9, "Anomaly", np.ones((1, 8, 8), dtype=np.uint8), np.ones((8, 8), dtype=np.uint8)),
        ]

        preds = model._customize_outputs(outputs, _inputs())

        assert isinstance(preds, PredictionBatch)
        assert preds.scores is not None
        torch.testing.assert_close(torch.stack(preds.scores), torch.tensor([0.1, 0.9]))
        assert all(score.dtype == torch.float32 for score in preds.scores)
        assert preds.labels is not None
        assert [label.item() for label in preds.labels] == [0, 1]
        assert all(label.dtype == torch.long for label in preds.labels)
        assert preds.masks is not None
        assert all(isinstance(mask, tv_tensors.Mask) for mask in preds.masks)
        assert [mask.shape for mask in preds.masks] == [torch.Size([1, 8, 8]), torch.Size([1, 8, 8])]
        assert all(mask.dtype == torch.uint8 for mask in preds.masks)

    def test_customize_outputs_label_token_and_flipped_label_order(self) -> None:
        model = _model(labels=["Anomaly", "Normal"])
        outputs = [
            _result(0.8, "defect", np.zeros((8, 8), dtype=np.uint8)),
            _result(0.2, None, np.zeros((8, 8), dtype=np.uint8)),
            _result(0.7, "", np.zeros((8, 8), dtype=np.uint8)),
        ]
        inputs = SampleBatch(
            images=torch.zeros(3, 3, 8, 8),
            imgs_info=[_image_info(i) for i in range(3)],
        )

        preds = model._customize_outputs(outputs, inputs)

        assert preds.labels is not None
        assert [label.item() for label in preds.labels] == [0, 1, 0]

    def test_customize_outputs_preserves_aux_outputs(self) -> None:
        model = _model()
        outputs = [
            _result(
                0.1,
                "Normal",
                np.zeros((8, 8), dtype=np.uint8),
                saliency_map=np.ones((1, 2, 4, 4), dtype=np.float32),
                feature_vector=np.ones((1, 1, 3), dtype=np.float32),
            ),
        ]

        preds = model._customize_outputs(outputs, _inputs(batch_size=1))

        assert preds.saliency_map is not None
        assert preds.saliency_map[0].shape == (2, 4, 4)
        assert preds.feature_vector is not None
        assert preds.feature_vector[0].shape == (1, 3)

    def test_prepare_metric_inputs_stacks_labels_and_resizes_masks(self) -> None:
        model = _model()
        preds = PredictionBatch(
            images=torch.zeros(2, 3, 8, 8),
            scores=[torch.tensor(0.1), torch.tensor(0.9)],
            masks=[
                tv_tensors.Mask(torch.zeros(1, 4, 4, dtype=torch.uint8)),
                tv_tensors.Mask(torch.ones(2, 2, dtype=torch.uint8)),
            ],
        )
        inputs = _inputs()

        metric_inputs = cast("dict[str, Any]", model.prepare_metric_inputs(preds, inputs))

        assert metric_inputs["preds"].shape == (2,)
        torch.testing.assert_close(metric_inputs["preds"], torch.tensor([0.1, 0.9]))
        assert metric_inputs["target"].dtype == torch.long
        torch.testing.assert_close(metric_inputs["target"], torch.tensor([0, 1]))
        assert [mask.shape for mask in metric_inputs["pred_masks"]] == [torch.Size([8, 8]), torch.Size([8, 8])]
        assert [mask.shape for mask in metric_inputs["target_masks"]] == [torch.Size([8, 8]), torch.Size([8, 8])]

    def test_prepare_metric_inputs_handles_tensor_labels_and_missing_masks(self) -> None:
        model = _model()
        preds = PredictionBatch(
            images=torch.zeros(2, 3, 8, 8),
            scores=[torch.tensor(0.1), torch.tensor(0.9)],
            masks=[tv_tensors.Mask(torch.zeros(1, 8, 8, dtype=torch.uint8))],
        )
        inputs = _inputs(with_masks=False)
        cast("Any", inputs).labels = torch.tensor([0, 1])

        metric_inputs = cast("dict[str, Any]", model.prepare_metric_inputs(preds, inputs))

        assert metric_inputs["target"].shape == (2,)
        assert metric_inputs["target_masks"] is None
        assert [mask.shape for mask in metric_inputs["pred_masks"]] == [torch.Size([8, 8])]


class TestOVEngineAnomalyTaskDerivation:
    def test_derive_task_from_onnx_anomaly(self, tmp_path: Path) -> None:
        x_input = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
        y_output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1])
        node = helper.make_node("Identity", inputs=["input"], outputs=["output"])
        graph = helper.make_graph([node], "anomaly_graph", [x_input], [y_output])
        onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        metadata = {
            ("model_info", "task_type"): "anomaly_detection",
            ("model_info", "model_type"): "AnomalibAnomalyDetection",
        }
        for key, value in metadata.items():
            prop = onnx_model.metadata_props.add()
            prop.key = " ".join(key)
            prop.value = str(value)
        onnx_path = tmp_path / "anomaly.onnx"
        onnx.save(onnx_model, onnx_path)

        engine = OVEngine.__new__(OVEngine)
        assert engine._derive_task_from_onnx(onnx_path) == TaskType.ANOMALY_DETECTION

    def test_derive_task_from_ir_anomaly(self, tmp_path: Path) -> None:
        ir_path = tmp_path / "anomaly.xml"
        ir_path.write_text(
            '<net><rt_info><task_type value="anomaly_detection"/></rt_info></net>',
            encoding="utf-8",
        )

        engine = OVEngine.__new__(OVEngine)
        assert engine._derive_task_from_ir(ir_path) == TaskType.ANOMALY_DETECTION
