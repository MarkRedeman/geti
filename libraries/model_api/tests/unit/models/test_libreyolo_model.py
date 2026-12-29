#
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

"""Unit tests for LibreYOLO Model API wrappers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from model_api.adapters.inference_adapter import InferenceAdapter
from model_api.models.libreyolo import (
    DetectionCandidates,
    LibreYOLOClassification,
    LibreYOLODetection,
    LibreYOLOSemanticSegmentation,
    _decode_libreyolo26_detection,
    _decode_yolo_style_detection,
    _top_class_candidates,
)
from model_api.models.model import Model
from model_api.models.result import DetectionResult


class _FakeAdapter:
    def __init__(self, metadata: dict[str, str] | None = None) -> None:
        self.metadata = metadata or {}

    def get_rt_info(self, path):
        key = path[-1]
        if key not in self.metadata:
            msg = "Cannot get runtime attribute. Path to runtime attribute is incorrect."
            raise RuntimeError(msg)
        return SimpleNamespace(astype=lambda _t: self.metadata[key])


def _make_detection_wrapper(metadata: dict[str, str] | None = None) -> LibreYOLODetection:
    model = object.__new__(LibreYOLODetection)
    model.inference_adapter = _FakeAdapter(metadata)
    model.w = 640
    model.h = 640
    model.params = SimpleNamespace(
        confidence_threshold=0.25,
        nms_execute=True,
        agnostic_nms=False,
        iou_threshold=0.5,
        nms_max_predictions=100,
        resize_type="fit_to_window_letterbox",
        labels=["cat", "dog"],
    )
    return model


def test_top_class_candidates_multi_label():
    boxes = np.array(
        [
            [[10, 10, 50, 50], [100, 100, 140, 140]],
        ],
        dtype=np.float32,
    )
    scores = np.array(
        [
            [[0.9, 0.1], [0.2, 0.8]],
        ],
        dtype=np.float32,
    )
    result = _top_class_candidates(boxes, scores, conf_threshold=0.5, width=640, height=640)
    assert isinstance(result, DetectionCandidates)
    assert result.labels.tolist() == [0, 1]
    np.testing.assert_allclose(result.scores, [0.9, 0.8], atol=1e-6)


def test_libreyolo26_decoder_reads_named_outputs():
    outputs = {
        "boxes": np.array([[[10.0, 20.0, 30.0, 40.0]]], dtype=np.float32),
        "scores": np.array([[[0.1, 0.9]]], dtype=np.float32),
    }
    result = _decode_libreyolo26_detection(outputs, conf_threshold=0.25, width=640, height=640)
    assert result.labels.tolist() == [1]
    np.testing.assert_allclose(result.boxes, [[10, 20, 30, 40]], atol=1e-5)


def test_libreyolo26_decoder_clips_and_filters_empty_boxes():
    outputs = {
        "boxes": np.array([[[-5.0, 10.0, 10.0, 20.0], [50.0, 50.0, 50.0, 60.0]]], dtype=np.float32),
        "scores": np.array([[[0.9, 0.0], [0.9, 0.0]]], dtype=np.float32),
    }
    result = _decode_libreyolo26_detection(outputs, conf_threshold=0.25, width=32, height=32)
    assert len(result.boxes) == 1
    np.testing.assert_allclose(result.boxes[0], [0, 10, 10, 20], atol=1e-5)


def test_yolo_style_decoder_pre_nms():
    # [1, 5, 8]: 4 box coords + 1 class score, eight anchors
    pred = np.zeros((1, 5, 8), dtype=np.float32)
    pred[0, :4, 0] = [10.0, 10.0, 20.0, 20.0]
    pred[0, 4, 0] = 0.9
    pred[0, :4, 1] = [100.0, 100.0, 140.0, 140.0]
    pred[0, 4, 1] = 0.1
    result = _decode_yolo_style_detection({"output": pred}, conf_threshold=0.5, width=640, height=640)
    assert result.labels.tolist() == [0]
    np.testing.assert_allclose(result.boxes, [[10, 10, 20, 20]], atol=1e-5)


def test_yolo_style_decoder_embedded_nms():
    pred = np.array(
        [[[10.0, 10.0, 20.0, 20.0, 0.9, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]],
        dtype=np.float32,
    )
    result = _decode_yolo_style_detection({"output": pred}, conf_threshold=0.25, width=640, height=640)
    assert result.labels.tolist() == [1]
    np.testing.assert_allclose(result.scores, [0.9], atol=1e-5)


def test_detection_wrapper_postprocess_libreyolo26():
    wrapper = _make_detection_wrapper({"libreyolo_family": "libreyolo26"})
    outputs = {
        "boxes": np.array(
            [[[10.0, 10.0, 50.0, 50.0], [12.0, 12.0, 52.0, 52.0], [100.0, 100.0, 140.0, 140.0]]],
            dtype=np.float32,
        ),
        "scores": np.array(
            [[[0.9, 0.0], [0.8, 0.0], [0.0, 0.7]]],
            dtype=np.float32,
        ),
    }
    meta = {
        "original_shape": (640, 640, 3),
        "resized_shape": (640, 640, 3),
        "resize_info": {
            "inverted_scale_x": 1.0,
            "inverted_scale_y": 1.0,
            "pad_left": 0,
            "pad_top": 0,
        },
    }
    result = wrapper.postprocess(outputs, meta)
    assert isinstance(result, DetectionResult)
    # Two overlapping class-0 boxes collapse to one; class-1 box stays.
    assert len(result.bboxes) == 2
    assert result.labels.tolist() == [0, 1]
    assert result.label_names == ["cat", "dog"]
    np.testing.assert_allclose(result.bboxes[0], [10, 10, 50, 50], atol=1e-4)


def test_detection_wrapper_rejects_unknown_family():
    wrapper = _make_detection_wrapper({"libreyolo_family": "unknown_family"})
    outputs = {
        "boxes": np.zeros((1, 1, 4), dtype=np.float32),
        "scores": np.zeros((1, 1, 1), dtype=np.float32),
    }
    meta = {"original_shape": (640, 640, 3), "resize_info": {}}
    with pytest.raises(Exception, match="No LibreYOLO detection decoder"):
        wrapper.postprocess(outputs, meta)


def test_wrappers_registered():
    assert Model.get_model_class("LibreYOLODetection") is LibreYOLODetection
    assert Model.get_model_class("LibreYOLOClassification") is LibreYOLOClassification
    assert Model.get_model_class("LibreYOLOSemanticSegmentation") is LibreYOLOSemanticSegmentation
    assert isinstance(_FakeAdapter(), InferenceAdapter) is False
