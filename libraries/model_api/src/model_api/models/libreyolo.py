#
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

"""Model API wrappers for LibreYOLO exported models.

LibreYOLO exports carry their family/task metadata next to the Geti metadata.
The wrappers below read that metadata and dispatch post-processing to a
per-family decoder. New LibreYOLO families can be added by registering a
decoder function instead of adding a new Model API wrapper class.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .classification import ClassificationModel
from .detection_model import DetectionModel
from .parameters import ParameterRegistry
from .result import DetectionResult
from .segmentation import SegmentationModel

_MAX_CANDIDATES = 10_000


@dataclass(frozen=True)
class DetectionCandidates:
    """Pre-NMS detections in model input pixel coordinates."""

    boxes: np.ndarray  # (N, 4) xyxy
    scores: np.ndarray  # (N,)
    labels: np.ndarray  # (N,) class ids


def _finish_candidates(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    width: int,
    height: int,
) -> DetectionCandidates:
    """Validate, filter empty/invalid boxes and cap the candidate count."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if not len(boxes):
        return DetectionCandidates(
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            labels=np.empty((0,), dtype=np.int64),
        )
    boxes = boxes.copy()
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, width)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, height)
    valid = (
        np.isfinite(boxes).all(axis=1) & np.isfinite(scores) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    )
    boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
    if len(scores) > _MAX_CANDIDATES:
        keep = np.argpartition(scores, -_MAX_CANDIDATES)[-_MAX_CANDIDATES:]
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    return DetectionCandidates(boxes=boxes, scores=scores, labels=labels)


def _top_class_candidates(
    boxes: np.ndarray,
    scores: np.ndarray,
    *,
    conf_threshold: float,
    width: int,
    height: int,
) -> DetectionCandidates:
    """Build candidates from per-class score maps ``scores [N, nc]``."""
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if boxes.ndim == 3:
        boxes = boxes[0]
    if scores.ndim == 3:
        scores = scores[0]
    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        msg = f"Expected boxes shaped [N, 4], got {boxes.shape}"
        raise ValueError(msg)
    if scores.ndim != 2:
        msg = f"Expected scores shaped [N, num_classes], got {scores.shape}"
        raise ValueError(msg)
    if boxes.shape[0] != scores.shape[0]:
        msg = f"Boxes and scores anchor counts differ: {boxes.shape[0]} vs {scores.shape[0]}"
        raise ValueError(msg)
    cells, classes = np.nonzero(scores > conf_threshold)
    found = scores[cells, classes]
    return _finish_candidates(boxes[cells], found, classes, width=width, height=height)


def _decode_libreyolo26_detection(
    outputs: dict[str, np.ndarray],
    *,
    conf_threshold: float,
    width: int,
    height: int,
) -> DetectionCandidates:
    """LibreYOLO26 detection: decoded ``boxes`` [B,N,4] and ``scores`` [B,N,nc]."""
    boxes = outputs.get("boxes")
    scores = outputs.get("scores")
    if boxes is None or scores is None:
        # Some converters rename outputs; fall back to positional outputs when
        # there are exactly two of them.
        values = list(outputs.values())
        if len(values) != 2:
            msg = f"LibreYOLO26 detection expects 'boxes' and 'scores' outputs, got outputs: {list(outputs)}"
            raise ValueError(msg)
        boxes, scores = values
    return _top_class_candidates(
        boxes,
        scores,
        conf_threshold=conf_threshold,
        width=width,
        height=height,
    )


def _decode_yolo_style_detection(
    outputs: dict[str, np.ndarray],
    *,
    conf_threshold: float,
    width: int,
    height: int,
) -> DetectionCandidates:
    """Pre-NMS YOLO-style output ``[B, 4+nc, N]`` with xyxy boxes + scores.

    Also accepts the embedded-NMS output ``[B, max_det, 6]`` where rows are
    ``[x1, y1, x2, y2, score, class]``.
    """
    output = outputs.get("output")
    if output is None:
        output = next(iter(outputs.values()))
    output = np.asarray(output, dtype=np.float32)
    if output.ndim == 3:
        output = output[0]
    if output.ndim != 2:
        msg = f"Expected a rank-2/3 detection output, got shape {output.shape}"
        raise ValueError(msg)

    # Embedded NMS: rows are [x1, y1, x2, y2, score, class] (zero padded).
    if output.shape[1] == 6 and output.shape[0] != 6:
        rows = output[output[:, 4] > conf_threshold]
        if not len(rows):
            return DetectionCandidates(
                boxes=np.empty((0, 4), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                labels=np.empty((0,), dtype=np.int64),
            )
        rows = rows[rows[:, 4] > 0]
        return _finish_candidates(
            rows[:, :4],
            rows[:, 4],
            rows[:, 5].astype(np.int64),
            width=width,
            height=height,
        )

    # Pre-NMS layout: [4 + nc, N]. Transpose to [N, 4 + nc].
    pred = output.T if output.shape[0] <= 512 and output.shape[1] > output.shape[0] else output
    if pred.shape[1] < 5:
        msg = f"Expected at least 5 columns in YOLO output, got {pred.shape}"
        raise ValueError(msg)
    return _top_class_candidates(
        pred[:, :4],
        pred[:, 4:],
        conf_threshold=conf_threshold,
        width=width,
        height=height,
    )


DetectorDecoder = Callable[..., DetectionCandidates]

_DETECTION_DECODERS: dict[str, DetectorDecoder] = {
    "libreyolo26": _decode_libreyolo26_detection,
    # YOLO9-family outputs share the pre-NMS [B, 4+nc, N] layout.
    "yolo9": _decode_yolo_style_detection,
    "yolo9_e2e": _decode_yolo_style_detection,
    "yolo9_p2": _decode_yolo_style_detection,
    "yolonas": _decode_yolo_style_detection,
    "yolox": _decode_yolo_style_detection,
    "yolo7": _decode_yolo_style_detection,
}


class _LibreYOLOMetadataMixin:
    """Read LibreYOLO metadata embedded in the exported model."""

    def _ly_meta(self, key: str, default: str | None = None) -> str | None:
        try:
            value = self.inference_adapter.get_rt_info(["model_info", key]).astype(str)
        except RuntimeError:
            value = None
        if value is None or value == "":
            return default
        return value

    @property
    def libreyolo_family(self) -> str:
        """Canonical LibreYOLO family name from export metadata."""
        family = self._ly_meta("libreyolo_family") or self._ly_meta("model_family")
        if not family:
            self.raise_error(
                "Missing LibreYOLO family metadata (model_info/libreyolo_family). Re-export the model with getitune.",
            )
        return family.lower()

    @property
    def libreyolo_task(self) -> str:
        """Canonical LibreYOLO task name from export metadata."""
        return (self._ly_meta("libreyolo_task") or self._ly_meta("task") or "").lower()


class LibreYOLODetection(_LibreYOLOMetadataMixin, DetectionModel):
    """Detection wrapper for LibreYOLO exported models."""

    __model__ = "LibreYOLODetection"

    def postprocess(self, outputs: dict[str, Any], meta: dict) -> DetectionResult:
        family = self.libreyolo_family
        decoder = _DETECTION_DECODERS.get(family)
        if decoder is None:
            supported = ", ".join(sorted(_DETECTION_DECODERS))
            self.raise_error(
                f"No LibreYOLO detection decoder for family '{family}'. Supported families: {supported}.",
            )
        candidates = decoder(
            outputs,
            conf_threshold=float(self.params.confidence_threshold),
            width=self.w,
            height=self.h,
        )

        boxes = candidates.boxes
        scores = candidates.scores
        labels = candidates.labels
        if len(boxes):
            keep = self._calculate_nms(boxes=boxes, scores=scores, labels=labels)
            keep = np.asarray(keep, dtype=np.int64)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

        # DetectionModel._resize_detections works in normalized coordinates.
        normalized = boxes.astype(np.float32).copy()
        if len(normalized):
            normalized[:, 0::2] /= float(self.w)
            normalized[:, 1::2] /= float(self.h)
        result = DetectionResult(
            bboxes=normalized,
            labels=labels.astype(np.int32),
            scores=scores.astype(np.float32),
            saliency_map=np.ndarray(0),
            feature_vector=np.ndarray(0),
        )
        self._resize_detections(result, meta)
        self._add_label_names(result)
        return result


class LibreYOLOClassification(_LibreYOLOMetadataMixin, ClassificationModel):
    """Classification wrapper for LibreYOLO exported models."""

    __model__ = "LibreYOLOClassification"

    @classmethod
    def parameters(cls) -> dict[str, Any]:
        parameters = super().parameters()
        parameters.update(
            ParameterRegistry.merge(
                ParameterRegistry.TOP_K,
                ParameterRegistry.LABELS,
                ParameterRegistry.CONFIDENCE_THRESHOLD,
                ParameterRegistry.OUTPUT_RAW_SCORES,
            ),
        )
        return parameters


class LibreYOLOSemanticSegmentation(_LibreYOLOMetadataMixin, SegmentationModel):
    """Semantic segmentation wrapper for LibreYOLO exported models."""

    __model__ = "LibreYOLOSemanticSegmentation"
