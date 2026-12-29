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
from .image_model import ImageModel
from .parameters import ParameterRegistry
from .result import DetectionResult, InstanceSegmentationResult
from .segmentation import SegmentationModel
from .utils import ResizeMetadata, calculate_nms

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
    if output.shape[1] == 6 and output.shape[0] <= 512:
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
    # Families exporting (boxes, scores) or [B, N, 4+nc] / [B, 4+nc, N]
    # decoded boxes + per-class scores before NMS.
    "ppyoloe": _decode_libreyolo26_detection,
    "yolo9": _decode_yolo_style_detection,
    "yolo9_e2e": _decode_yolo_style_detection,
    "yolo9_p2": _decode_yolo_style_detection,
    "yolox": _decode_yolo_style_detection,
    "rtmdet": _decode_yolo_style_detection,
    "picodet": _decode_yolo_style_detection,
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

    @classmethod
    def parameters(cls) -> dict[str, Any]:
        parameters = super().parameters()
        parameters.update(ParameterRegistry.CONFIDENCE_THRESHOLD)
        return parameters


_QUALITY_WEIGHTS: dict[str, dict[str, float]] = {
    "segment": {"n": 0.65, "s": 0.65, "m": 0.75, "l": 0.65, "xl": 0.65},
}


def _bilinear_sample_maps(maps: np.ndarray, py: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Sample ``maps [K, Hp, Wp]`` at pixel-center coordinates ``(py, px)``."""
    _, hp, wp = maps.shape
    y0 = np.floor(py).astype(np.int64)
    x0 = np.floor(px).astype(np.int64)
    wy = (py - y0).astype(np.float32)[:, None]
    wx = (px - x0).astype(np.float32)[None, :]
    out = np.zeros((maps.shape[0], len(py), len(px)), dtype=np.float32)
    for dy, wy_sel in ((0, 1.0 - wy), (1, wy)):
        yy = y0 + dy
        valid_y = (yy >= 0) & (yy < hp)
        yy_c = np.clip(yy, 0, hp - 1)
        for dx, wx_sel in ((0, 1.0 - wx), (1, wx)):
            xx = x0 + dx
            valid_x = (xx >= 0) & (xx < wp)
            xx_c = np.clip(xx, 0, wp - 1)
            weight = (wy_sel * wx_sel)[None, :, :]
            valid = (valid_y[:, None] & valid_x[None, :])[None, :, :]
            out += maps[:, yy_c[:, None], xx_c[None, :]] * weight * valid
    return out


def _decode_instance_masks(
    coefficients: np.ndarray,
    prototypes: np.ndarray,
    boxes: np.ndarray,
    *,
    resize_meta: ResizeMetadata,
    model_width: int,
    model_height: int,
    orig_width: int,
    orig_height: int,
    chunk_size: int = 32,
) -> np.ndarray:
    """Decode LibreYOLO26 mask coefficients into full-image binary masks."""
    if not len(coefficients):
        return np.zeros((0, orig_height, orig_width), dtype=np.uint8)
    protos = np.asarray(prototypes, dtype=np.float32)
    if protos.ndim == 4:
        protos = protos[0]
    coeffs = np.asarray(coefficients, dtype=np.float32)
    if coeffs.ndim == 3:
        coeffs = coeffs[0]
    ratio = 1.0 / float(resize_meta.inverted_scale_x)
    pad_left = float(resize_meta.pad_left)
    pad_top = float(resize_meta.pad_top)
    xs = np.arange(orig_width, dtype=np.float32) + 0.5
    ys = np.arange(orig_height, dtype=np.float32) + 0.5
    px = ((xs * ratio + pad_left) / float(model_width)) * protos.shape[-1] - 0.5
    py = ((ys * ratio + pad_top) / float(model_height)) * protos.shape[-2] - 0.5
    grid_x = xs[None, :]
    grid_y = ys[:, None]
    masks: list[np.ndarray] = []
    for start in range(0, len(coeffs), chunk_size):
        coeff_chunk = coeffs[start : start + chunk_size]
        box_chunk = boxes[start : start + chunk_size]
        logits = np.einsum("km,mhw->khw", coeff_chunk, protos)
        sampled = _bilinear_sample_maps(logits, py, px)
        x1 = box_chunk[:, 0][:, None, None]
        y1 = box_chunk[:, 1][:, None, None]
        x2 = box_chunk[:, 2][:, None, None]
        y2 = box_chunk[:, 3][:, None, None]
        inside = (
            (grid_x[None, :, :] >= x1)
            & (grid_x[None, :, :] <= x2)
            & (grid_y[None, :, :] >= y1)
            & (grid_y[None, :, :] <= y2)
        )
        chunk_masks = (sampled > 0.0) & inside
        masks.append(chunk_masks.astype(np.uint8))
    return np.concatenate(masks, axis=0) if masks else np.zeros((0, orig_height, orig_width), dtype=np.uint8)


class LibreYOLOInstanceSegmentation(_LibreYOLOMetadataMixin, ImageModel):
    """Instance segmentation wrapper for LibreYOLO exported models."""

    __model__ = "LibreYOLOInstanceSegmentation"

    @classmethod
    def parameters(cls) -> dict[str, Any]:
        parameters = super().parameters()
        parameters.update(
            ParameterRegistry.merge(
                ParameterRegistry.CONFIDENCE_THRESHOLD,
                ParameterRegistry.LABELS,
                ParameterRegistry.NMS,
            ),
        )
        return parameters

    def postprocess(self, outputs: dict[str, Any], meta: dict) -> InstanceSegmentationResult:
        if self.libreyolo_family != "libreyolo26":
            self.raise_error(
                f"No LibreYOLO instance segmentation decoder for family '{self.libreyolo_family}'.",
            )
        values = [outputs.get(key) for key in ("boxes", "scores", "mask_coefficients", "prototypes", "quality")]
        if any(value is None for value in values):
            if len(outputs) != 5:
                self.raise_error(
                    f"LibreYOLO26 segmentation expects boxes/scores/mask_coefficients/prototypes/quality, "
                    f"got {list(outputs)}",
                )
            values = list(outputs.values())
        boxes_raw, scores_raw, coeffs_raw, protos_raw, quality_raw = (np.asarray(value) for value in values)
        boxes = boxes_raw[0] if boxes_raw.ndim == 3 else boxes_raw
        scores = scores_raw[0] if scores_raw.ndim == 3 else scores_raw
        coefficients = coeffs_raw[0] if coeffs_raw.ndim == 3 else coeffs_raw
        prototypes = protos_raw[0] if protos_raw.ndim == 4 else protos_raw
        quality = np.asarray(quality_raw, dtype=np.float32).reshape(-1)

        conf_threshold = float(self.params.confidence_threshold)
        cells, classes = np.nonzero(scores > conf_threshold)
        found = scores[cells, classes]
        candidate_boxes = np.asarray(boxes[cells], dtype=np.float32).reshape(-1, 4)
        finite = np.isfinite(candidate_boxes).all(axis=1) & np.isfinite(found)
        candidate_boxes = candidate_boxes[finite]
        found = found[finite]
        cells = cells[finite]
        classes = classes[finite]
        candidate_boxes = candidate_boxes.copy()
        candidate_boxes[:, 0::2] = np.clip(candidate_boxes[:, 0::2], 0, self.w)
        candidate_boxes[:, 1::2] = np.clip(candidate_boxes[:, 1::2], 0, self.h)
        valid = (candidate_boxes[:, 2] > candidate_boxes[:, 0]) & (candidate_boxes[:, 3] > candidate_boxes[:, 1])
        candidate_boxes, found, cells, classes = (
            candidate_boxes[valid],
            found[valid],
            cells[valid],
            classes[valid],
        )
        if len(found) > _MAX_CANDIDATES:
            keep_top = np.argpartition(found, -_MAX_CANDIDATES)[-_MAX_CANDIDATES:]
            candidate_boxes, found, cells, classes = (
                candidate_boxes[keep_top],
                found[keep_top],
                cells[keep_top],
                classes[keep_top],
            )
        if len(found):
            keep = np.asarray(
                calculate_nms(
                    boxes=candidate_boxes,
                    scores=found,
                    labels=classes,
                    execute_nms=bool(self.params.nms_execute),
                    agnostic_nms=bool(self.params.agnostic_nms),
                    iou_threshold=float(self.params.iou_threshold),
                    max_predictions=int(self.params.nms_max_predictions),
                ),
                dtype=np.int64,
            )
            candidate_boxes, found, cells, classes = (
                candidate_boxes[keep],
                found[keep],
                cells[keep],
                classes[keep],
            )

        size = (self._ly_meta("libreyolo_size") or "n").lower()
        quality_weight = _QUALITY_WEIGHTS["segment"].get(size, 0.65)
        fused = (
            np.clip(found, 1e-7, 1.0) ** (1.0 - quality_weight)
            * np.clip(
                quality[cells],
                1e-7,
                1.0,
            )
            ** quality_weight
        )
        keep_fused = fused > conf_threshold
        fused = fused[keep_fused]
        order = np.argsort(-fused)
        candidate_boxes = candidate_boxes[keep_fused][order]
        classes = classes[keep_fused][order]
        cells = cells[keep_fused][order]
        fused = fused[order]
        if len(fused):
            limit = int(self.params.nms_max_predictions)
            if limit > 0:
                candidate_boxes, classes, cells, fused = (
                    candidate_boxes[:limit],
                    classes[:limit],
                    cells[:limit],
                    fused[:limit],
                )

        orig_height, orig_width = meta["original_shape"][:2]
        resize_meta = ResizeMetadata.compute(
            original_width=orig_width,
            original_height=orig_height,
            model_width=self.w,
            model_height=self.h,
            resize_type=self.params.resize_type,
        )
        boxes_orig = candidate_boxes.astype(np.float32).copy()
        boxes_orig[:, 0::2] = (boxes_orig[:, 0::2] - resize_meta.pad_left) * resize_meta.inverted_scale_x
        boxes_orig[:, 1::2] = (boxes_orig[:, 1::2] - resize_meta.pad_top) * resize_meta.inverted_scale_y
        np.clip(
            boxes_orig,
            0.0,
            [orig_width, orig_height, orig_width, orig_height],
            out=boxes_orig,
        )
        masks = _decode_instance_masks(
            coefficients[cells],
            prototypes,
            boxes_orig,
            resize_meta=resize_meta,
            model_width=self.w,
            model_height=self.h,
            orig_width=orig_width,
            orig_height=orig_height,
        )
        labels = classes.astype(np.int32) + 1
        labels_list = self.params.labels
        label_names = [
            labels_list[int(label) - 1] if labels_list and int(label) - 1 < len(labels_list) else f"#{int(label) - 1}"
            for label in labels
        ]
        return InstanceSegmentationResult(
            bboxes=np.round(boxes_orig).astype(np.int32),
            labels=labels,
            scores=fused.astype(np.float32),
            masks=masks,
            label_names=label_names,
            saliency_map=[],
            feature_vector=np.ndarray(0),
        )
