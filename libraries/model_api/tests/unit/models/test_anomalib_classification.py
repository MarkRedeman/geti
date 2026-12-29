#
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

"""Unit tests for the AnomalibClassification wrapper and metadata-driven AnomalyDetection."""

from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import MagicMock

import numpy as np
import pytest

from model_api.adapters.inference_adapter import InferenceAdapter
from model_api.models import (
    AnomalibClassification,
    AnomalyDetection,
    AnomalyResult,
    ClassificationResult,
    Model,
)

_RT_INFO_ERROR = RuntimeError(
    "Cannot get runtime attribute. Path to runtime attribute is incorrect.",
)

_PADIM_METADATA = {
    "model_type": "AnomalibClassification",
    "task_type": "classification",
    "labels": "Normal Anomaly",
    "multilabel": "False",
    "intensity_mode": "scale_to_unit",
    "input_dtype": "u8",
    "resize_type": "standard",
    "pad_value": "0",
    "anomalib_model_name": "Padim",
    "anomalib_learning_type": "fit",
    "anomalib_image_threshold": "0.65",
    "anomalib_pixel_threshold": "0.55",
    "anomalib_normalization_scale": "1.25",
    "anomalib_task": "classification",
}


@dataclass
class FakeMetadata:
    names: set = field(default_factory=set)
    shape: list = field(default_factory=list)
    layout: str = ""
    precision: str = ""
    type: str = ""
    meta: dict = field(default_factory=dict)


class _MetaValue:
    """Mimics the OpenVINO rt_info value interface used by Model._load_config."""

    def __init__(self, value: object) -> None:
        self._value = str(value)

    def astype(self, _dtype: object) -> str:
        return self._value


def _rt_info_side_effect(metadata: dict[str, object] | None):
    metadata = metadata or {}

    def get_rt_info(path: list[str]) -> _MetaValue:
        if len(path) == 2 and path[0] == "model_info" and path[1] in metadata:
            return _MetaValue(metadata[path[1]])
        raise _RT_INFO_ERROR

    return get_rt_info


def _make_adapter(
    outputs: dict[str, tuple[int, ...]] | None = None,
    rt_info: dict[str, object] | None = None,
    input_shape: tuple[int, ...] = (1, 3, 224, 224),
) -> MagicMock:
    adapter = MagicMock(spec=InferenceAdapter)
    adapter.get_input_layers.return_value = {
        "image": FakeMetadata(shape=list(input_shape), layout="NCHW"),
    }
    output_layers = outputs or {"output": (1, 1)}
    adapter.get_output_layers.return_value = {
        name: FakeMetadata(shape=list(shape)) for name, shape in output_layers.items()
    }
    adapter.get_rt_info.side_effect = _rt_info_side_effect(rt_info)
    adapter.embed_preprocessing = MagicMock()
    adapter.load_model.return_value = None
    return adapter


def _make_model(
    metadata: dict[str, object] | None = None,
    configuration: dict[str, object] | None = None,
    outputs: dict[str, tuple[int, ...]] | None = None,
    cls=AnomalibClassification,
):
    adapter = _make_adapter(outputs=outputs, rt_info=metadata)
    return cls(adapter, configuration=configuration or {})


class TestMetadataThresholds:
    def test_reads_anomalib_metadata_defaults(self):
        model = _make_model(metadata=_PADIM_METADATA, configuration={})
        assert model.params.image_threshold == pytest.approx(0.65)
        assert model.params.pixel_threshold == pytest.approx(0.55)
        assert model.params.normalization_scale == pytest.approx(1.25)
        assert model.params.task == "classification"

    def test_reads_optional_anomalib_task(self):
        metadata = {
            **_PADIM_METADATA,
            "anomalib_task": "detection",
        }
        model = _make_model(metadata=metadata, configuration={})
        assert model.params.task == "detection"

    def test_explicit_configuration_takes_precedence(self):
        model = _make_model(
            metadata=_PADIM_METADATA,
            configuration={
                "image_threshold": 0.2,
                "normalization_scale": 2.0,
                "task": "segmentation",
            },
        )
        assert model.params.image_threshold == pytest.approx(0.2)
        assert model.params.normalization_scale == pytest.approx(2.0)
        assert model.params.task == "segmentation"
        # Not overridden in config, so metadata is still used.
        assert model.params.pixel_threshold == pytest.approx(0.55)

    def test_falls_back_to_defaults_without_metadata(self):
        model = _make_model(metadata=None, configuration={})
        assert model.params.image_threshold == pytest.approx(0.5)
        assert model.params.pixel_threshold == pytest.approx(0.5)
        assert model.params.normalization_scale == pytest.approx(1.0)
        assert model.params.task == "classification"

    def test_invalid_float_metadata_is_ignored(self):
        metadata = {
            "anomalib_image_threshold": "not-a-number",
            "anomalib_pixel_threshold": "",
            "anomalib_normalization_scale": "None",
            "anomalib_task": "unknown",
        }
        model = _make_model(metadata=metadata, configuration={})
        assert model.params.image_threshold == pytest.approx(0.5)
        assert model.params.pixel_threshold == pytest.approx(0.5)
        assert model.params.normalization_scale == pytest.approx(1.0)
        assert model.params.task == "classification"

    def test_anomaly_detection_uses_metadata_defaults(self):
        model = _make_model(
            metadata=_PADIM_METADATA,
            configuration={},
            cls=AnomalyDetection,
        )
        assert model.params.image_threshold == pytest.approx(0.65)
        assert model.params.pixel_threshold == pytest.approx(0.55)
        assert model.params.normalization_scale == pytest.approx(1.25)

    def test_preload_loads_model_after_metadata_is_applied(self):
        adapter = _make_adapter(rt_info=_PADIM_METADATA)
        model = AnomalibClassification(adapter, configuration={}, preload=True)
        assert model.model_loaded is True
        assert model.params.image_threshold == pytest.approx(0.65)
        adapter.load_model.assert_called_once()


class TestSingleOutputPostprocess:
    def test_high_anomaly_map_predicts_anomaly(self):
        model = _make_model(configuration={"labels": ["Normal", "Anomaly"]})
        anomaly_map = np.ones((1, 1, 32, 32), dtype=np.float32) * 0.9
        result = model.postprocess({"output": anomaly_map}, {"original_shape": (100, 100, 3)})

        assert isinstance(result, ClassificationResult)
        assert len(result.top_labels) == 2
        top = result.top_labels[0]
        assert top.id == 1
        assert top.name == "Anomaly"
        assert top.confidence == pytest.approx(0.9)
        second = result.top_labels[1]
        assert second.id == 0
        assert second.name == "Normal"
        assert second.confidence == pytest.approx(0.1)
        np.testing.assert_allclose(result.raw_scores, [0.1, 0.9], atol=1e-6)

    def test_low_anomaly_map_predicts_normal(self):
        model = _make_model(configuration={"labels": ["Normal", "Anomaly"]})
        anomaly_map = np.ones((1, 1, 32, 32), dtype=np.float32) * 0.1
        result = model.postprocess({"output": anomaly_map}, {"original_shape": (100, 100, 3)})

        assert len(result.top_labels) == 2
        top = result.top_labels[0]
        assert top.id == 0
        assert top.name == "Normal"
        assert top.confidence == pytest.approx(0.9)
        second = result.top_labels[1]
        assert second.id == 1
        assert second.name == "Anomaly"
        assert second.confidence == pytest.approx(0.1)
        np.testing.assert_allclose(result.raw_scores, [0.9, 0.1], atol=1e-6)

    def test_single_1d_score_is_treated_as_anomaly_score(self):
        model = _make_model(
            configuration={"labels": ["Normal", "Anomaly"]},
            outputs={"output": (1,)},
        )
        result = model.postprocess(
            {"output": np.array([0.8], dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )

        assert result.top_labels[0].id == 1
        assert result.top_labels[0].confidence == pytest.approx(0.8)
        assert result.top_labels[1].confidence == pytest.approx(0.2)

    def test_metadata_threshold_maps_score_to_probability(self):
        metadata = {
            "anomalib_image_threshold": "0.7",
            "anomalib_normalization_scale": "0.4",
        }
        model = _make_model(metadata=metadata, configuration={"labels": ["Normal", "Anomaly"]})
        outputs = {"output": np.full((1, 1, 16, 16), 0.8, dtype=np.float32)}
        result = model.postprocess(outputs, {"original_shape": (100, 100, 3)})

        # p = clip((0.8 - (0.7 - 0.4 / 2)) / 0.4, 0, 1) = 0.75
        assert result.top_labels[0].id == 1
        assert result.top_labels[0].confidence == pytest.approx(0.75)
        assert result.top_labels[1].confidence == pytest.approx(0.25)

    def test_non_positive_normalization_scale_falls_back_to_threshold(self):
        metadata = {
            "anomalib_image_threshold": "0.5",
            "anomalib_normalization_scale": "0.0",
        }
        model = _make_model(metadata=metadata, configuration={"labels": ["Normal", "Anomaly"]})

        high = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.6, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert high.top_labels[0].id == 1
        assert high.top_labels[0].confidence == pytest.approx(1.0)

        low = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.4, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert low.top_labels[0].id == 0
        assert low.top_labels[0].confidence == pytest.approx(1.0)


class TestFourOutputPostprocess:
    def test_uses_pred_score(self):
        outputs = {
            "pred_score": np.array([0.8], dtype=np.float32),
            "pred_label": np.array([0]),
            "pred_mask": np.zeros((1, 1, 32, 32), dtype=np.float32),
            "anomaly_map": np.ones((1, 1, 32, 32), dtype=np.float32) * 0.5,
        }
        model = _make_model(
            configuration={"labels": ["Normal", "Anomaly"]},
            outputs={
                "pred_score": (1,),
                "pred_label": (1,),
                "pred_mask": (1, 1, 32, 32),
                "anomaly_map": (1, 1, 32, 32),
            },
        )
        result = model.postprocess(outputs, {"original_shape": (100, 100, 3)})

        assert result.top_labels[0].id == 1
        assert result.top_labels[0].name == "Anomaly"
        assert result.top_labels[0].confidence == pytest.approx(0.8)
        assert result.top_labels[1].id == 0
        assert result.top_labels[1].confidence == pytest.approx(0.2)

    def test_four_outputs_use_already_normalized_pred_score(self):
        metadata = {
            "anomalib_image_threshold": "36.0",
            "anomalib_normalization_scale": "17.5",
            "anomalib_outputs_normalized": "True",
        }
        outputs = {
            "pred_score": np.array([0.8], dtype=np.float32),
            "pred_label": np.array([1]),
            "pred_mask": np.zeros((1, 1, 32, 32), dtype=np.float32),
            "anomaly_map": np.ones((1, 1, 32, 32), dtype=np.float32) * 0.5,
        }
        model = _make_model(
            metadata=metadata,
            configuration={"labels": ["Normal", "Anomaly"]},
            outputs={
                "pred_score": (1,),
                "pred_label": (1,),
                "pred_mask": (1, 1, 32, 32),
                "anomaly_map": (1, 1, 32, 32),
            },
        )
        result = model.postprocess(outputs, {"original_shape": (100, 100, 3)})

        assert result.top_labels[0].id == 1
        assert result.top_labels[0].confidence == pytest.approx(0.8)
        assert result.top_labels[1].confidence == pytest.approx(0.2)

    def test_four_outputs_can_be_raw_when_metadata_says_unnormalized(self):
        metadata = {
            "anomalib_image_threshold": "0.7",
            "anomalib_normalization_scale": "0.4",
            "anomalib_outputs_normalized": "False",
        }
        outputs = {
            "pred_score": np.array([0.8], dtype=np.float32),
            "pred_label": np.array([1]),
            "pred_mask": np.zeros((1, 1, 16, 16), dtype=np.float32),
            "anomaly_map": np.ones((1, 1, 16, 16), dtype=np.float32),
        }
        model = _make_model(
            metadata=metadata,
            configuration={"labels": ["Normal", "Anomaly"]},
            outputs={
                "pred_score": (1,),
                "pred_label": (1,),
                "pred_mask": (1, 1, 16, 16),
                "anomaly_map": (1, 1, 16, 16),
            },
        )
        result = model.postprocess(outputs, {"original_shape": (100, 100, 3)})

        assert result.top_labels[0].confidence == pytest.approx(0.75)


class TestLabels:
    def test_defaults_to_normal_and_anomaly_when_labels_missing(self):
        model = _make_model(configuration={})
        result = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.8, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert [(label.id, label.name) for label in result.top_labels] == [
            (1, "Anomaly"),
            (0, "Normal"),
        ]

    def test_reversed_label_order_keeps_ids(self):
        model = _make_model(configuration={"labels": ["Anomaly", "Normal"]})
        result = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.9, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert [(label.id, label.name) for label in result.top_labels] == [
            (0, "Anomaly"),
            (1, "Normal"),
        ]
        assert result.top_labels[0].confidence == pytest.approx(0.9)
        np.testing.assert_allclose(result.raw_scores, [0.9, 0.1], atol=1e-6)

    def test_detects_anomaly_label_by_name(self):
        model = _make_model(configuration={"labels": ["Normal", "Defect"]})
        result = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.8, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert result.top_labels[0].id == 1
        assert result.top_labels[0].name == "Defect"

    def test_labels_from_metadata(self):
        model = _make_model(metadata=_PADIM_METADATA, configuration={})
        result = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.8, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert [(label.id, label.name) for label in result.top_labels] == [
            (1, "Anomaly"),
            (0, "Normal"),
        ]


class TestRegistrationAndCompatibility:
    def test_model_class_discovery(self):
        assert Model.get_model_class("AnomalibClassification") is AnomalibClassification
        assert "AnomalibClassification" in Model.available_wrappers()

    def test_onnx_adapter_is_allowed(self):
        from model_api.adapters.onnx_adapter import ONNXRuntimeAdapter

        adapter = MagicMock(spec=ONNXRuntimeAdapter)
        adapter.get_input_layers.return_value = {
            "image": FakeMetadata(shape=[1, 3, 224, 224], layout="NCHW"),
        }
        adapter.get_output_layers.return_value = {"output": FakeMetadata(shape=[1, 1])}
        adapter.get_rt_info.side_effect = _rt_info_side_effect(None)
        adapter.embed_preprocessing = MagicMock()

        model = AnomalibClassification(adapter, configuration={})
        assert isinstance(model, AnomalibClassification)

    def test_anomaly_detection_postprocess_still_returns_anomaly_result(self):
        model = _make_model(
            metadata=_PADIM_METADATA,
            configuration={"labels": ["Normal", "Anomaly"]},
            cls=AnomalyDetection,
        )
        spatial = np.ones((1, 1, 32, 32), dtype=np.float32) * 0.9
        result = model.postprocess({"output": spatial}, {"original_shape": (100, 100, 3)})
        assert isinstance(result, AnomalyResult)
        assert result.anomaly_map.shape == (100, 100)
        assert result.pred_mask.shape == (100, 100)
        assert result.pred_label == "Anomaly"
