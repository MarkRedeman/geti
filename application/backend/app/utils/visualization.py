# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import base64
import io
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING

import cv2
import numpy as np
from loguru import logger
from PIL import Image

from app.utils.singleton import Singleton

if TYPE_CHECKING:
    from model_api.models.result import (
        AnomalyResult,
        ClassificationResult,
        DetectionResult,
        InstanceSegmentationResult,
        Result,
    )

# Mapping of label name to the colour used to render it, e.g. {"cat": "#00FF00"}.
# Colours are hex strings (as stored on the project labels) or (R, G, B) tuples.
LabelColors = Mapping[str, str | tuple[int, int, int]]


def _compute_scale(image: np.ndarray) -> float:
    """Compute a font/outline scale factor based on the image's longer edge.

    Uses SCALE_BASELINE (720p longer edge = 1280) as the reference: at 1280px the
    scale is 1.0; at 4K (3840px) the scale is ~3.0. Never shrinks below 1.0.
    """
    from model_api.visualizer.defaults import SCALE_BASELINE

    if image is None or image.size == 0:
        return 1.0
    h, w = image.shape[:2]
    longer_edge = float(max(int(h), int(w)))
    return max(1.0, longer_edge / float(SCALE_BASELINE))


class VisualizerCreator(ABC):
    """Abstract base class for visualizer creators."""

    @abstractmethod
    def create_visualization(
        self,
        original_image: np.ndarray,
        predictions: "Result",
        label_colors: LabelColors | None = None,
    ) -> np.ndarray:
        """Create a visualization of the predictions on the original image.

        Args:
            original_image: RGB numpy image to draw on.
            predictions: Model API prediction result.
            label_colors: Optional mapping of label name to colour, used to render the
                predictions with the colours defined on the project labels. Labels absent
                from the mapping keep their automatically assigned palette colour.
        """


class ClassificationVisualizerCreator(VisualizerCreator):
    """Creator for classification visualizations."""

    def create_visualization(  # pyrefly: ignore[bad-override]
        self,
        original_image: np.ndarray,
        predictions: "ClassificationResult",
        label_colors: LabelColors | None = None,
    ) -> np.ndarray:
        from model_api.visualizer.scene import ClassificationScene

        image_pil = Image.fromarray(original_image)
        scale = _compute_scale(original_image)
        classification_scene = ClassificationScene(
            image=image_pil,
            result=predictions,
            scale=scale,
            label_colors=label_colors,
        )
        rendered = classification_scene.render()
        return np.array(rendered)


class AnomalyVisualizerCreator(VisualizerCreator):
    """Creator for anomaly detection visualizations."""

    def create_visualization(  # pyrefly: ignore[bad-override]
        self,
        original_image: np.ndarray,
        predictions: "AnomalyResult",
        label_colors: LabelColors | None = None,
    ) -> np.ndarray:
        from model_api.visualizer.scene import AnomalyScene

        image_pil = Image.fromarray(original_image)
        scale = _compute_scale(original_image)
        anomaly_scene = AnomalyScene(
            image=image_pil,
            result=predictions,
            scale=scale,
            label_colors=label_colors,
        )
        rendered = anomaly_scene.render()
        return np.array(rendered)


class DetectionVisualizerCreator(VisualizerCreator):
    """Creator for detection visualizations."""

    def create_visualization(  # pyrefly: ignore[bad-override]
        self,
        original_image: np.ndarray,
        predictions: "DetectionResult",
        label_colors: LabelColors | None = None,
    ) -> np.ndarray:
        from model_api.visualizer import BoundingBox, Flatten, Label
        from model_api.visualizer.scene import DetectionScene

        image_pil = Image.fromarray(original_image)
        scale = _compute_scale(original_image)
        detection_scene = DetectionScene(
            image=image_pil,
            result=predictions,
            layout=Flatten(BoundingBox, Label),
            scale=scale,
            label_colors=label_colors,
        )
        rendered = detection_scene.render()
        return np.array(rendered)


class InstanceSegmentationVisualizerCreator(VisualizerCreator):
    """Creator for instance segmentation visualizations."""

    def create_visualization(  # pyrefly: ignore[bad-override]
        self,
        original_image: np.ndarray,
        predictions: "InstanceSegmentationResult",
        label_colors: LabelColors | None = None,
    ) -> np.ndarray:
        from model_api.visualizer import Flatten, Label, Polygon
        from model_api.visualizer.scene import InstanceSegmentationScene

        image_pil = Image.fromarray(original_image)
        scale = _compute_scale(original_image)
        segmentation_scene = InstanceSegmentationScene(
            image=image_pil,
            result=predictions,
            layout=Flatten(Polygon, Label),
            scale=scale,
            label_colors=label_colors,
        )
        rendered = segmentation_scene.render()
        return np.array(rendered)


class VisualizationDispatcher(metaclass=Singleton):
    """Dispatcher for creating visualizations."""

    def __init__(self) -> None:
        from model_api.models.result import (
            AnomalyResult,
            ClassificationResult,
            DetectionResult,
            InstanceSegmentationResult,
        )

        self._creator_map: dict[type["Result"], VisualizerCreator] = {
            DetectionResult: DetectionVisualizerCreator(),
            ClassificationResult: ClassificationVisualizerCreator(),
            InstanceSegmentationResult: InstanceSegmentationVisualizerCreator(),
            AnomalyResult: AnomalyVisualizerCreator(),
        }

    def create_visualization(
        self,
        original_image: np.ndarray,
        predictions: "Result",
        label_colors: LabelColors | None = None,
    ) -> np.ndarray | None:
        if original_image.size == 0:
            raise ValueError("The image provided through the 'original_image' parameter cannot be empty.")

        creator = self._creator_map.get(type(predictions))
        if creator is not None:
            return creator.create_visualization(original_image, predictions, label_colors)
        logger.error("Visualization for {} is not supported.", type(predictions))
        return None


def _to_2d_uint8_anomaly_map(anomaly_map: np.ndarray | None) -> np.ndarray | None:
    """Reduce an anomaly map to a 2D uint8 array."""
    if anomaly_map is None:
        return None
    map_array = np.squeeze(np.asarray(anomaly_map))
    if map_array.ndim > 2:
        map_array = map_array[0]
    if map_array.ndim != 2 or map_array.size == 0:
        return None

    is_float_map = np.issubdtype(map_array.dtype, np.floating)
    map_float = np.nan_to_num(map_array.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if is_float_map and float(map_float.max()) <= 1.0:
        map_float = map_float * 255.0
    return np.clip(map_float, 0.0, 255.0).astype(np.uint8)


def _to_2d_binary_mask(pred_mask: np.ndarray | None, target_shape: tuple[int, int]) -> np.ndarray | None:
    """Reduce an optional mask to a 2D bool array matching ``target_shape``."""
    if pred_mask is None:
        return None
    mask_array = np.asarray(pred_mask)
    while mask_array.ndim > 2:
        mask_array = mask_array[0]
    if mask_array.shape != target_shape:
        mask_array = cv2.resize(
            mask_array.astype(np.uint8),
            (target_shape[1], target_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return mask_array > 0


def _downscale_overlay(
    map_uint8: np.ndarray,
    mask_array: np.ndarray | None,
    max_dimension: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Downscale the heatmap and mask preserving aspect ratio when they exceed *max_dimension*."""
    height, width = map_uint8.shape[:2]
    longest_edge = max(height, width)
    if longest_edge <= max_dimension:
        return map_uint8, mask_array
    scale = max_dimension / longest_edge
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    map_uint8 = cv2.resize(map_uint8, new_size, interpolation=cv2.INTER_AREA)
    if mask_array is not None:
        mask_array = cv2.resize(mask_array.astype(np.uint8), new_size, interpolation=cv2.INTER_NEAREST) > 0
    return map_uint8, mask_array


def anomaly_heatmap_overlay_data_url(
    anomaly_map: np.ndarray,
    pred_mask: np.ndarray | None = None,
    *,
    max_dimension: int = 1024,
) -> str | None:
    """Encode an anomaly map as a transparent RGBA heatmap PNG data URL.

    The overlay is sized to the anomaly map and can be drawn over the original image in the UI.
    Very large maps are downscaled preserving aspect ratio to keep the response payload small.

    Args:
        anomaly_map: 2D (or squeezable) uint8/float anomaly heatmap. Float maps are normalized
            into ``[0, 255]`` when their max does not exceed 1.
        pred_mask: Optional binary anomaly mask used to emphasize thresholded regions.
        max_dimension: Maximum width/height of the encoded overlay.

    Returns:
        A ``data:image/png;base64,...`` string, or ``None`` when the map is empty/invalid.
    """
    map_uint8 = _to_2d_uint8_anomaly_map(anomaly_map)
    if map_uint8 is None:
        return None
    mask_array = _to_2d_binary_mask(pred_mask, (map_uint8.shape[0], map_uint8.shape[1]))
    map_uint8, mask_array = _downscale_overlay(map_uint8, mask_array, max_dimension)

    color_bgr = cv2.applyColorMap(map_uint8, cv2.COLORMAP_TURBO)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    intensity = map_uint8.astype(np.float32) / 255.0
    alpha = np.clip((intensity - 0.15) / 0.85, 0.0, 1.0) * 0.65
    if mask_array is not None and mask_array.any():
        alpha = np.where(mask_array, np.maximum(alpha, 0.6), alpha)
    rgba = np.dstack([color_rgb, np.round(alpha * 255.0).astype(np.uint8)])

    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class Visualizer:
    @staticmethod
    def overlay_predictions(
        original_image: np.ndarray,
        predictions: "Result",
        label_colors: LabelColors | None = None,
    ) -> np.ndarray:
        """Overlay predictions on the original image.

        Args:
            original_image: BGR/RGB numpy image.
            predictions: Model API prediction result.
            label_colors: Optional mapping of label name to colour (e.g. the colours of the
                project labels), so that the rendered predictions match the project's label
                colours. Labels absent from the mapping keep their default palette colour.
        """
        try:
            visualization = VisualizationDispatcher().create_visualization(
                original_image, predictions, label_colors=label_colors
            )
            if visualization is None:
                return original_image
        except Exception:
            logger.exception("An error occurred while creating visualization, returning original image.")
            return original_image
        return visualization
