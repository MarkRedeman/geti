#
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

"""Unit tests for the native AnomalibAnomalyDetection wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import MagicMock

import numpy as np
import pytest

from model_api.adapters.inference_adapter import InferenceAdapter
from model_api.models import (
    AnomalibAnomalyDetection,
    AnomalyResult,
    Model,
)
from model_api.models.model import WrapperError

_RT_INFO_ERROR = RuntimeError(
    "Cannot get runtime attribute. Path to runtime attribute is incorrect.",
)

_ANOMALIB_METADATA = {
    "model_type": "AnomalibAnomalyDetection",
    "task_type": "anomaly_detection",
    "labels": "Normal Anomaly",
    "intensity_mode": "scale_to_unit",
    "input_dtype": "u8",
    "resize_type": "standard",
    "pad_value": "0",
    "anomalib_model_name": "Padim",
    "anomalib_learning_type": "fit",
    "anomalib_image_threshold": "0.7",
    "anomalib_pixel_threshold": "0.7",
    "anomalib_normalization_scale": "0.4",
    "anomalib_task": "anomaly_detection",
    "anomalib_outputs_normalized": "False",
}

_FOUR_OUTPUTS = {
    "pred_score": (1,),
    "pred_label": (1,),
    "pred_mask": (1, 1, 32, 32),
    "anomaly_map": (1, 1, 32, 32),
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
    preload: bool = False,
):
    adapter = _make_adapter(outputs=outputs, rt_info=metadata)
    return AnomalibAnomalyDetection(adapter, configuration=configuration or {}, preload=preload)


def _normalized_outputs(
    pred_score: float = 0.8,
    mask_values: np.ndarray | None = None,
    map_peak: float = 0.75,
) -> dict[str, np.ndarray]:
    mask = np.zeros((1, 1, 32, 32), dtype=np.float32)
    if mask_values is None:
        mask[:, :, 8:24, 8:24] = 1.0
    else:
        mask[...] = mask_values
    anomaly_map = np.zeros((1, 1, 32, 32), dtype=np.float32)
    anomaly_map[:, :, 8:24, 8:24] = map_peak
    return {
        "pred_score": np.array([pred_score], dtype=np.float32),
        "pred_label": np.array([1 if pred_score >= 0.5 else 0]),
        "pred_mask": mask.astype(bool),
        "anomaly_map": anomaly_map,
    }


class TestMetadata:
    def test_reads_anomalib_metadata_defaults(self):
        model = _make_model(metadata=_ANOMALIB_METADATA, configuration={})
        assert model.params.image_threshold == pytest.approx(0.7)
        assert model.params.pixel_threshold == pytest.approx(0.7)
        assert model.params.normalization_scale == pytest.approx(0.4)
        assert model.params.labels == ["Normal", "Anomaly"]

    def test_explicit_configuration_takes_precedence(self):
        model = _make_model(
            metadata=_ANOMALIB_METADATA,
            configuration={
                "image_threshold": 0.2,
                "pixel_threshold": 0.3,
                "normalization_scale": 2.0,
                "task": "segmentation",
                "labels": ["Good", "Defect"],
            },
        )
        assert model.params.image_threshold == pytest.approx(0.2)
        assert model.params.pixel_threshold == pytest.approx(0.3)
        assert model.params.normalization_scale == pytest.approx(2.0)
        assert model.params.task == "segmentation"
        assert model.params.labels == ["Good", "Defect"]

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

    def test_preload_loads_model_after_metadata_is_applied(self):
        adapter = _make_adapter(outputs=_FOUR_OUTPUTS, rt_info=_ANOMALIB_METADATA)
        model = AnomalibAnomalyDetection(adapter, configuration={}, preload=True)
        assert model.model_loaded is True
        assert model.params.image_threshold == pytest.approx(0.7)
        adapter.load_model.assert_called_once()


class TestPixelNormalizationScaleMetadata:
    def test_raw_anomaly_map_uses_embedded_pixel_scale(self):
        metadata = {
            **_ANOMALIB_METADATA,
            "anomalib_image_threshold": "0.5",
            "anomalib_normalization_scale": "2.0",
            "anomalib_pixel_threshold": "0.5",
            "anomalib_pixel_normalization_scale": "10.0",
            "anomalib_outputs_normalized": "False",
        }
        model = _make_model(metadata=metadata, configuration={}, outputs=_FOUR_OUTPUTS)
        anomaly_map = np.zeros((1, 1, 32, 32), dtype=np.float32)
        anomaly_map[...] = 5.0
        outputs = {
            "pred_score": np.array([1.0], dtype=np.float32),
            "pred_label": np.array([0]),
            "pred_mask": np.zeros((1, 1, 32, 32), dtype=bool),
            "anomaly_map": anomaly_map,
        }
        result = model.postprocess(outputs, {"original_shape": (32, 32, 3)})
        assert result.anomaly_map is not None
        assert result.anomaly_map.max() == pytest.approx(242, abs=1)
        assert result.pred_score == pytest.approx(0.75, abs=0.01)


class TestFourOutputPostprocess:
    def test_normalized_four_outputs_return_anomaly_result(self):
        metadata = {
            **_ANOMALIB_METADATA,
            "anomalib_image_threshold": "36.0",
            "anomalib_pixel_threshold": "36.0",
            "anomalib_normalization_scale": "17.5",
            "anomalib_outputs_normalized": "True",
        }
        model = _make_model(metadata=metadata, configuration={}, outputs=_FOUR_OUTPUTS)
        result = model.postprocess(_normalized_outputs(0.8), {"original_shape": (100, 120, 3)})

        assert isinstance(result, AnomalyResult)
        assert result.pred_score == pytest.approx(0.8)
        assert result.pred_score >= 0.0
        assert result.pred_score <= 1.0
        assert result.pred_label == "Anomaly"
        assert result.anomaly_map is not None
        assert result.anomaly_map.shape == (100, 120)
        assert result.anomaly_map.dtype == np.uint8
        assert result.anomaly_map.min() >= 0
        assert result.anomaly_map.max() <= 255
        assert result.anomaly_map.max() > 0
        assert result.pred_mask is not None
        assert result.pred_mask.shape == (100, 120)
        assert result.pred_mask.dtype == np.uint8
        assert set(np.unique(result.pred_mask)).issubset({0, 1})
        assert result.pred_mask.max() == 1
        assert result.pred_boxes is not None
        assert result.pred_boxes.shape[1] == 4

    def test_normalized_four_outputs_predict_normal_and_empty_mask(self):
        metadata = {**_ANOMALIB_METADATA, "anomalib_outputs_normalized": "True"}
        model = _make_model(metadata=metadata, configuration={}, outputs=_FOUR_OUTPUTS)
        outputs = _normalized_outputs(
            0.2,
            mask_values=np.zeros((1, 1, 32, 32), dtype=np.float32),
            map_peak=0.2,
        )
        result = model.postprocess(outputs, {"original_shape": (100, 100, 3)})

        assert result.pred_label == "Normal"
        assert result.pred_score == pytest.approx(0.2)
        assert result.pred_mask is not None
        assert not result.pred_mask.any()
        assert result.pred_boxes is None

    def test_four_outputs_can_be_raw_when_metadata_says_unnormalized(self):
        model = _make_model(metadata=_ANOMALIB_METADATA, configuration={}, outputs=_FOUR_OUTPUTS)
        anomaly_map = np.full((1, 1, 16, 16), 0.4, dtype=np.float32)
        anomaly_map[:, :, 4:12, 4:12] = 0.8
        outputs = {
            "pred_score": np.array([0.8], dtype=np.float32),
            "pred_label": np.array([1]),
            "pred_mask": np.zeros((1, 1, 16, 16), dtype=np.float32),
            "anomaly_map": anomaly_map,
        }
        result = model.postprocess(outputs, {"original_shape": (100, 100, 3)})

        # p = clip((0.8 - (0.7 - 0.4 / 2)) / 0.4, 0, 1) = 0.75
        assert result.pred_score == pytest.approx(0.75)
        assert result.pred_label == "Anomaly"
        assert result.anomaly_map is not None
        # Raw map 0.4 maps to 0, raw map 0.8 maps to 0.75 -> ~191.
        assert result.anomaly_map.min() == 0
        assert result.anomaly_map.max() == pytest.approx(191, abs=1)
        assert result.pred_mask is not None
        assert result.pred_mask.max() == 1
        assert result.pred_boxes is not None

    def test_confidence_threshold_changes_label_and_mask(self):
        metadata = {
            **_ANOMALIB_METADATA,
            "anomalib_outputs_normalized": "True",
        }
        outputs = _normalized_outputs(0.7, map_peak=0.7)
        high_threshold_model = _make_model(
            metadata=metadata,
            configuration={"confidence_threshold": 0.8},
            outputs=_FOUR_OUTPUTS,
        )
        high_result = high_threshold_model.postprocess(outputs, {"original_shape": (64, 64, 3)})
        assert high_result.pred_label == "Normal"
        assert high_result.pred_mask is not None
        assert not high_result.pred_mask.any()

        low_threshold_model = _make_model(
            metadata=metadata,
            configuration={"confidence_threshold": 0.6},
            outputs=_FOUR_OUTPUTS,
        )
        low_result = low_threshold_model.postprocess(outputs, {"original_shape": (64, 64, 3)})
        assert low_result.pred_label == "Anomaly"
        assert low_result.pred_mask is not None
        assert low_result.pred_mask.any()

        low_threshold_model.set_param("confidence_threshold", 0.9)
        updated_result = low_threshold_model.postprocess(outputs, {"original_shape": (64, 64, 3)})
        assert updated_result.pred_label == "Normal"
        assert updated_result.pred_mask is not None
        assert not updated_result.pred_mask.any()

    def test_normalized_flag_is_clamped(self):
        metadata = {**_ANOMALIB_METADATA, "anomalib_outputs_normalized": "True"}
        model = _make_model(metadata=metadata, configuration={}, outputs=_FOUR_OUTPUTS)
        outputs = _normalized_outputs(1.4)
        outputs["anomaly_map"] = np.full((1, 1, 32, 32), 1.5, dtype=np.float32)
        result = model.postprocess(outputs, {"original_shape": (100, 100, 3)})

        assert result.pred_score == pytest.approx(1.0)
        assert result.pred_label == "Anomaly"
        assert result.anomaly_map is not None
        assert result.anomaly_map.max() == 255

    @pytest.mark.parametrize("target_shape", [(64, 48, 3), (64, 48), (48, 64, 3)])
    def test_resizes_to_various_original_shapes(self, target_shape):
        metadata = {**_ANOMALIB_METADATA, "anomalib_outputs_normalized": "True"}
        model = _make_model(metadata=metadata, configuration={}, outputs=_FOUR_OUTPUTS)
        result = model.postprocess(_normalized_outputs(0.8), {"original_shape": target_shape})

        expected_shape = (target_shape[0], target_shape[1])
        assert result.anomaly_map.shape == expected_shape
        assert result.pred_mask.shape == expected_shape

    def test_missing_or_invalid_original_shape_keeps_map_shape(self):
        metadata = {**_ANOMALIB_METADATA, "anomalib_outputs_normalized": "True"}
        model = _make_model(metadata=metadata, configuration={}, outputs=_FOUR_OUTPUTS)
        result = model.postprocess(_normalized_outputs(0.8), {})

        assert result.anomaly_map.shape == (32, 32)
        assert result.pred_mask.shape == (32, 32)


class TestSingleOutputPostprocess:
    def test_raw_single_map_uses_threshold_and_scale_formula(self):
        model = _make_model(metadata=_ANOMALIB_METADATA, configuration={})
        anomaly_map = np.full((1, 1, 32, 32), 0.4, dtype=np.float32)
        anomaly_map[:, :, 8:24, 8:24] = 0.8
        result = model.postprocess({"output": anomaly_map}, {"original_shape": (100, 100, 3)})

        assert isinstance(result, AnomalyResult)
        assert result.pred_score == pytest.approx(0.75)
        assert result.pred_label == "Anomaly"
        assert result.anomaly_map is not None
        assert result.anomaly_map.shape == (100, 100)
        assert result.anomaly_map.min() == 0
        assert result.anomaly_map.max() == pytest.approx(191, abs=1)
        assert result.pred_mask is not None
        assert result.pred_mask.shape == (100, 100)
        assert result.pred_mask.min() == 0
        assert result.pred_mask.max() == 1
        assert result.pred_boxes is not None

    def test_raw_single_scalar_uses_anomaly_probability_formula(self):
        model = _make_model(metadata=_ANOMALIB_METADATA, configuration={}, outputs={"output": (1,)})
        high = model.postprocess(
            {"output": np.array([0.8], dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert high.pred_score == pytest.approx(0.75)
        assert high.pred_label == "Anomaly"
        assert high.anomaly_map is None
        assert high.pred_mask is None
        assert high.pred_boxes is None

        low = model.postprocess(
            {"output": np.array([0.4], dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert low.pred_score == pytest.approx(0.0)
        assert low.pred_label == "Normal"
        assert low.anomaly_map is None
        assert low.pred_mask is None

    def test_single_1d_map_and_2d_map_are_supported(self):
        model = _make_model(metadata=_ANOMALIB_METADATA, configuration={}, outputs={"output": (32,)})
        map_1d = np.linspace(0.4, 0.8, 32, dtype=np.float32)
        result_1d = model.postprocess({"output": map_1d}, {"original_shape": (100, 100, 3)})
        assert result_1d.pred_score == pytest.approx(0.75)
        assert result_1d.anomaly_map is not None
        assert result_1d.anomaly_map.shape == (100, 100)

        model_2d = _make_model(metadata=_ANOMALIB_METADATA, configuration={}, outputs={"output": (32, 32)})
        result_2d = model_2d.postprocess({"output": map_1d.reshape(1, 32)}, {"original_shape": (100, 100, 3)})
        assert result_2d.pred_score == pytest.approx(0.75)
        assert result_2d.anomaly_map.shape == (100, 100)

    def test_single_output_with_normalized_metadata_is_clamped(self):
        metadata = {**_ANOMALIB_METADATA, "anomalib_outputs_normalized": "True"}
        model = _make_model(metadata=metadata, configuration={}, outputs={"output": (1, 1, 16, 16)})
        result = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.9, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert result.pred_score == pytest.approx(0.9)
        assert result.anomaly_map.max() == pytest.approx(230, abs=1)

    def test_non_positive_normalization_scale_falls_back_to_threshold(self):
        metadata = {
            "anomalib_image_threshold": "0.5",
            "anomalib_pixel_threshold": "0.5",
            "anomalib_normalization_scale": "0.0",
        }
        model = _make_model(metadata=metadata, configuration={})
        high = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.6, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert high.pred_score == pytest.approx(1.0)
        assert high.pred_label == "Anomaly"
        assert high.pred_mask.max() == 1

        low = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.4, dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert low.pred_score == pytest.approx(0.0)
        assert low.pred_label == "Normal"
        assert not low.pred_mask.any()
        assert low.pred_boxes is None

    def test_nan_outputs_are_sanitized(self):
        model = _make_model(metadata=_ANOMALIB_METADATA, configuration={}, outputs={"output": (1,)})
        result = model.postprocess(
            {"output": np.array([np.nan], dtype=np.float32)},
            {"original_shape": (100, 100, 3)},
        )
        assert np.isfinite(result.pred_score)
        assert result.pred_score == pytest.approx(0.0)
        assert result.pred_label == "Normal"

        model_map = _make_model(metadata=_ANOMALIB_METADATA, configuration={})
        anomaly_map = np.full((1, 1, 16, 16), 0.8, dtype=np.float32)
        anomaly_map[:, :, 0:4, 0:4] = np.nan
        result_map = model_map.postprocess({"output": anomaly_map}, {"original_shape": (32, 32, 3)})
        assert np.isfinite(result_map.pred_score)
        assert result_map.anomaly_map is not None
        assert not np.isnan(result_map.anomaly_map).any()

    def test_nan_metadata_thresholds_fall_back_to_defaults(self):
        metadata = {
            "anomalib_image_threshold": "nan",
            "anomalib_pixel_threshold": "inf",
            "anomalib_normalization_scale": "nan",
        }
        model = _make_model(metadata=metadata, configuration={})
        result = model.postprocess(
            {"output": np.full((1, 1, 16, 16), 0.8, dtype=np.float32)},
            {"original_shape": (32, 32, 3)},
        )
        assert np.isfinite(result.pred_score)
        assert result.anomaly_map is not None
        assert not np.isnan(result.anomaly_map).any()
        assert result.anomaly_map.max() == pytest.approx(204, abs=1)


class TestLabels:
    def test_defaults_to_normal_and_anomaly_when_labels_missing(self):
        metadata = {"anomalib_outputs_normalized": "True"}
        model = _make_model(metadata=metadata, configuration={}, outputs=_FOUR_OUTPUTS)
        result = model.postprocess(_normalized_outputs(0.9), {"original_shape": (100, 100, 3)})
        assert result.pred_label == "Anomaly"

        low = model.postprocess(_normalized_outputs(0.1), {"original_shape": (100, 100, 3)})
        assert low.pred_label == "Normal"

    def test_labels_from_metadata(self):
        metadata = {**_ANOMALIB_METADATA, "labels": "Good Defect", "anomalib_outputs_normalized": "True"}
        model = _make_model(metadata=metadata, configuration={}, outputs=_FOUR_OUTPUTS)
        high = model.postprocess(_normalized_outputs(0.8), {"original_shape": (100, 100, 3)})
        assert high.pred_label == "Defect"

        low = model.postprocess(_normalized_outputs(0.2), {"original_shape": (100, 100, 3)})
        assert low.pred_label == "Good"

    def test_reversed_label_order_is_resolved_by_name(self):
        metadata = {**_ANOMALIB_METADATA, "anomalib_outputs_normalized": "True"}
        model = _make_model(
            metadata=metadata,
            configuration={"labels": ["Anomaly", "Good"]},
            outputs=_FOUR_OUTPUTS,
        )
        high = model.postprocess(_normalized_outputs(0.8), {"original_shape": (100, 100, 3)})
        assert high.pred_label == "Anomaly"

        low = model.postprocess(_normalized_outputs(0.2), {"original_shape": (100, 100, 3)})
        assert low.pred_label == "Good"

    def test_invalid_label_count_raises(self):
        metadata = {**_ANOMALIB_METADATA, "anomalib_outputs_normalized": "True"}
        model = _make_model(
            metadata=metadata,
            configuration={"labels": ["Good", "Defect", "Other"]},
            outputs=_FOUR_OUTPUTS,
        )
        with pytest.raises(WrapperError):
            model.postprocess(_normalized_outputs(0.8), {"original_shape": (100, 100, 3)})


class TestRegistrationAndCompatibility:
    def test_model_class_discovery(self):
        assert Model.get_model_class("AnomalibAnomalyDetection") is AnomalibAnomalyDetection
        assert "AnomalibAnomalyDetection" in Model.available_wrappers()

    def test_onnx_adapter_is_allowed(self):
        from model_api.adapters.onnx_adapter import ONNXRuntimeAdapter

        adapter = MagicMock(spec=ONNXRuntimeAdapter)
        adapter.get_input_layers.return_value = {
            "image": FakeMetadata(shape=[1, 3, 224, 224], layout="NCHW"),
        }
        adapter.get_output_layers.return_value = {"output": FakeMetadata(shape=[1, 1])}
        adapter.get_rt_info.side_effect = _rt_info_side_effect(None)
        adapter.embed_preprocessing = MagicMock()

        model = AnomalibAnomalyDetection(adapter, configuration={})
        assert isinstance(model, AnomalibAnomalyDetection)
