#
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
"""ModelAPI wrappers for Anomalib models.

This implements two integrations:

* Option A: :class:`AnomalibClassification` exposes Anomalib anomaly scores as a
  binary classification result (``ClassificationResult``) with ``Normal`` and
  ``Anomaly`` labels.
* Option B: :class:`AnomalibAnomalyDetection` exposes the native anomaly result
  contract (``AnomalyResult``) with the anomaly map, mask, and optional boxes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from model_api.models.anomaly import AnomalyDetection
from model_api.models.parameters import ParameterRegistry
from model_api.models.result import AnomalyResult, ClassificationResult, Label

if TYPE_CHECKING:
    from model_api.adapters.inference_adapter import InferenceAdapter

_ANOMALY_LABEL_TOKENS = ("anomal", "defect", "bad", "abnormal")
_NORMAL_LABEL_TOKENS = ("normal", "good", "background", "ok", "healthy")


class AnomalibClassification(AnomalyDetection):
    """Anomalib anomaly model exposed as binary classification.

    Args:
        inference_adapter (InferenceAdapter): Inference adapter
        configuration (dict, optional): Configuration parameters. Defaults to {}.
        preload (bool, optional): Whether to preload the model. Defaults to False.

    Example:
        >>> from model_api.models import AnomalibClassification
        >>> import cv2
        >>> model = AnomalibClassification.create_model("./path_to_model.xml")
        >>> image = cv2.imread("path_to_image.jpg")
        >>> result = model.predict(image)
        ClassificationResult(
            top_labels=[(1, 'Anomaly', 0.8536462108391619), (0, 'Normal', 0.1463537891608381)],
            ...
        )
    """

    __model__ = "AnomalibClassification"

    def __init__(
        self,
        inference_adapter: InferenceAdapter,
        configuration: dict = {},
        preload: bool = False,
    ) -> None:
        super().__init__(inference_adapter, configuration, preload=preload)

    @classmethod
    def parameters(cls) -> dict[str, Any]:
        parameters = super().parameters()
        parameters.update(ParameterRegistry.CONFIDENCE_THRESHOLD)
        return parameters

    def _resolve_labels(self) -> tuple[list[str], int, int]:
        """Return labels and indices for ``(normal_id, anomaly_id)``."""
        labels = list(self.params.labels or [])
        if not labels:
            labels = ["Normal", "Anomaly"]
        if len(labels) != 2:
            self.raise_error(
                "AnomalibClassification expects exactly two labels (e.g. ['Normal', 'Anomaly']), "
                f"got {len(labels)}: {labels}",
            )

        anomaly_id = next(
            (
                index
                for index, label in enumerate(labels)
                if any(token in label.lower() for token in _ANOMALY_LABEL_TOKENS)
            ),
            len(labels) - 1,
        )
        normal_id = 1 - anomaly_id
        return labels, normal_id, anomaly_id

    def _anomaly_probability(self, raw_score: float) -> float:
        """Map a raw anomaly score to a calibrated probability in ``[0, 1]``."""
        threshold = float(self.params.image_threshold)
        scale = float(self.params.normalization_scale)
        if scale <= 0:
            return 1.0 if raw_score >= threshold else 0.0
        return float(np.clip((raw_score - (threshold - scale / 2.0)) / scale, 0.0, 1.0))

    def _outputs_are_normalized(self, four_outputs: bool) -> bool:
        """Return whether exported scores are already post-processed to ``[0, 1]``.

        Anomalib export includes its post-processor by default, producing the four
        named outputs with normalized ``pred_score``/``anomaly_map``. Single-output
        exports contain raw scores/maps that still need threshold normalization.
        """
        metadata = self._read_rt_info("anomalib_outputs_normalized")
        if metadata is not None:
            return metadata.strip().lower() in ("true", "1", "yes")
        return four_outputs

    def _extract_anomaly_score(self, outputs: dict[str, np.ndarray]) -> tuple[float, bool]:
        """Extract the image-level anomaly score and whether it is normalized."""
        anomalib_keys = ("pred_score", "pred_label", "pred_mask", "anomaly_map")
        if all(key in outputs for key in anomalib_keys):
            score = float(np.asarray(outputs["pred_score"]).reshape(-1)[0])
            return score, self._outputs_are_normalized(four_outputs=True)
        if "pred_score" in outputs:
            score = float(np.asarray(outputs["pred_score"]).reshape(-1)[0])
            return score, self._outputs_are_normalized(four_outputs=False)

        first_output_name = next(iter(self.outputs), None)
        if first_output_name is not None and first_output_name in outputs:
            predictions = outputs[first_output_name]
        else:
            predictions = outputs[next(iter(outputs))]
        predictions = np.asarray(predictions)
        return float(predictions.max()), self._outputs_are_normalized(four_outputs=False)

    def postprocess(self, outputs: dict[str, np.ndarray], meta: dict[str, Any]) -> ClassificationResult:
        """Post-process anomaly outputs into a two-class classification result.

        Args:
            outputs (Dict[str, np.ndarray]): Raw model outputs
            meta (Dict[str, Any]): Meta data containing the original image shape (unused)

        Returns:
            ClassificationResult: Results with both labels sorted by confidence
        """
        del meta
        raw_score, normalized = self._extract_anomaly_score(outputs)
        p_anomaly = float(np.clip(raw_score, 0.0, 1.0)) if normalized else self._anomaly_probability(raw_score)
        p_normal = 1.0 - p_anomaly

        labels, normal_id, anomaly_id = self._resolve_labels()
        normal_label = Label(id=normal_id, name=labels[normal_id], confidence=p_normal)
        anomaly_label = Label(id=anomaly_id, name=labels[anomaly_id], confidence=p_anomaly)

        top_labels = [anomaly_label, normal_label] if p_anomaly >= 0.5 else [normal_label, anomaly_label]

        raw_scores = np.zeros(2, dtype=np.float32)
        raw_scores[normal_id] = p_normal
        raw_scores[anomaly_id] = p_anomaly

        return ClassificationResult(
            top_labels=top_labels,
            saliency_map=np.ndarray(0),
            feature_vector=np.ndarray(0),
            raw_scores=raw_scores,
        )


class AnomalibAnomalyDetection(AnomalyDetection):
    """Native anomaly detection wrapper for Anomalib exports.

    Unlike :class:`AnomalibClassification`, which maps anomaly scores to a two-class
    :class:`ClassificationResult`, this wrapper keeps the native
    :class:`AnomalyResult` contract and returns the spatial anomaly map and mask.

    Metadata is read from the exported model using the standard Geti ``model_info``
    keys (``labels``, preprocessing settings) and Anomalib keys
    (``anomalib_image_threshold``, ``anomalib_pixel_threshold``,
    ``anomalib_normalization_scale``, ``anomalib_pixel_normalization_scale``,
    ``anomalib_task``, and ``anomalib_outputs_normalized``). Explicit configuration
    takes precedence.

    ``pred_score`` is the calibrated image-level anomaly probability in ``[0, 1]``
    (``1`` means anomalous), not the confidence of the predicted label. This differs
    from the legacy :class:`AnomalyDetection` wrapper, where ``pred_score`` is the
    confidence of the predicted class.

    Args:
        inference_adapter (InferenceAdapter): Inference adapter
        configuration (dict, optional): Configuration parameters. Defaults to {}.
        preload (bool, optional): Whether to preload the model. Defaults to False.

    Example:
        >>> from model_api.models import AnomalibAnomalyDetection
        >>> import cv2
        >>> model = AnomalibAnomalyDetection.create_model("./path_to_model.xml")
        >>> image = cv2.imread("path_to_image.jpg")
        >>> result = model.predict(image)
        AnomalyResult(anomaly_map=array(..., dtype=uint8), pred_boxes=..., pred_label='Anomaly',
                      pred_mask=array(..., dtype=uint8), pred_score=0.85)
    """

    __model__ = "AnomalibAnomalyDetection"
    _pixel_normalization_scale: float | None = None

    def __init__(
        self,
        inference_adapter: InferenceAdapter,
        configuration: dict = {},
        preload: bool = False,
    ) -> None:
        super().__init__(inference_adapter, configuration, preload=preload)

    def _apply_anomalib_metadata_defaults(self) -> None:
        super()._apply_anomalib_metadata_defaults()
        raw_value = self._read_rt_info("anomalib_pixel_normalization_scale")
        if raw_value is None:
            self._pixel_normalization_scale = None
            return
        try:
            value = float(raw_value)
        except ValueError:
            self.logger.warning(f"Ignoring invalid Anomalib metadata anomalib_pixel_normalization_scale={raw_value!r}")
            self._pixel_normalization_scale = None
            return
        self._pixel_normalization_scale = value if np.isfinite(value) and value > 0 else None

    @classmethod
    def parameters(cls) -> dict[str, Any]:
        parameters = super().parameters()
        parameters.update(ParameterRegistry.CONFIDENCE_THRESHOLD)
        return parameters

    def _resolve_labels(self) -> tuple[list[str], int, int]:
        """Return labels and indices for ``(normal_id, anomaly_id)``."""
        labels = list(self.params.labels or [])
        if not labels:
            labels = ["Normal", "Anomaly"]
        if len(labels) != 2:
            self.raise_error(
                "AnomalibAnomalyDetection expects exactly two labels (e.g. ['Normal', 'Anomaly']), "
                f"got {len(labels)}: {labels}",
            )

        anomaly_id = next(
            (
                index
                for index, label in enumerate(labels)
                if any(token in label.lower() for token in _ANOMALY_LABEL_TOKENS)
            ),
            None,
        )
        if anomaly_id is None:
            normal_id = next(
                (
                    index
                    for index, label in enumerate(labels)
                    if any(token in label.lower() for token in _NORMAL_LABEL_TOKENS)
                ),
                None,
            )
            anomaly_id = 1 - normal_id if normal_id is not None else len(labels) - 1
        normal_id = 1 - anomaly_id
        return labels, normal_id, anomaly_id

    def _outputs_are_normalized(self, four_outputs: bool) -> bool:
        """Return whether exported scores are already post-processed to ``[0, 1]``."""
        metadata = self._read_rt_info("anomalib_outputs_normalized")
        if metadata is not None:
            return metadata.strip().lower() in ("true", "1", "yes")
        return four_outputs

    @staticmethod
    def _calibrate(tensor: np.ndarray | float, threshold: float, scale: float) -> np.ndarray | float:
        """Map a raw score or anomaly map to the normalized ``[0, 1]`` range."""
        tensor_array = np.asarray(tensor, dtype=np.float32)
        threshold = float(threshold)
        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0:
            result = (tensor_array >= threshold).astype(np.float32)
        else:
            result = np.clip(
                (tensor_array - (threshold - scale / 2.0)) / scale,
                0.0,
                1.0,
            ).astype(np.float32)
        if np.ndim(tensor) == 0:
            return float(result)
        return result

    @staticmethod
    def _finite_first(tensor: np.ndarray) -> float:
        """Return the first scalar value as a finite float."""
        array = np.asarray(tensor, dtype=np.float32).reshape(-1)
        if array.size == 0:
            return 0.0
        value = float(array[0])
        return value if np.isfinite(value) else 0.0

    @staticmethod
    def _spatial_array(tensor: np.ndarray) -> np.ndarray:
        """Reduce an arbitrary tensor shape to a finite 2D float array."""
        array = np.nan_to_num(
            np.asarray(tensor, dtype=np.float32),
            nan=0.0,
            posinf=1e6,
            neginf=-1e6,
        )
        array = np.squeeze(array)
        if array.ndim == 0:
            array = array.reshape(1, 1)
        elif array.ndim == 1:
            array = array.reshape(1, -1)
        while array.ndim > 2:
            array = array[0]
        return array.astype(np.float32, copy=False)

    @staticmethod
    def _binary_mask(tensor: np.ndarray) -> np.ndarray:
        """Convert a boolean or numeric mask tensor to a 2D uint8 ``{0, 1}`` mask."""
        array = np.asarray(tensor)
        if array.dtype == bool:
            binary = array.astype(np.uint8)
        elif np.issubdtype(array.dtype, np.floating):
            array = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            binary = (array >= 0.5).astype(np.uint8)
        else:
            binary = (array > 0).astype(np.uint8)

        binary = np.squeeze(binary)
        if binary.ndim == 0:
            binary = binary.reshape(1, 1)
        elif binary.ndim == 1:
            binary = binary.reshape(1, -1)
        while binary.ndim > 2:
            binary = binary[0]
        return binary.astype(np.uint8, copy=False)

    @staticmethod
    def _target_shape(meta: dict[str, Any]) -> tuple[int, int] | None:
        """Extract the original ``(height, width)`` from prediction metadata."""
        original_shape = meta.get("original_shape") if meta else None
        if original_shape is None:
            return None
        try:
            height, width = int(original_shape[0]), int(original_shape[1])
        except (TypeError, ValueError, IndexError):
            return None
        if height <= 0 or width <= 0:
            return None
        return height, width

    @staticmethod
    def _finite_param(value: Any, default: float) -> float:
        """Return ``value`` as a finite float, falling back to ``default``."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return number if np.isfinite(number) else default

    @staticmethod
    def _resize_anomaly_map(anomaly_map: np.ndarray, target_shape: tuple[int, int] | None) -> np.ndarray:
        anomaly_map = np.nan_to_num(anomaly_map, nan=0.0, posinf=1.0, neginf=0.0)
        anomaly_map_uint8 = np.round(np.clip(anomaly_map, 0.0, 1.0) * 255.0).astype(np.uint8)
        if target_shape is not None and anomaly_map_uint8.shape != target_shape:
            anomaly_map_uint8 = cv2.resize(
                anomaly_map_uint8,
                (target_shape[1], target_shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        return anomaly_map_uint8

    @staticmethod
    def _resize_mask(mask: np.ndarray, target_shape: tuple[int, int] | None) -> np.ndarray:
        mask_uint8 = mask.astype(np.uint8, copy=False)
        if target_shape is not None and mask_uint8.shape != target_shape:
            mask_uint8 = cv2.resize(
                mask_uint8,
                (target_shape[1], target_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        return np.ascontiguousarray(mask_uint8, dtype=np.uint8)

    def _extract_single_output(self, outputs: dict[str, np.ndarray]) -> tuple[float, np.ndarray | None]:
        """Extract the raw score and optional spatial map from a single output tensor."""
        first_output_name = next(iter(self.outputs), None)
        if first_output_name is not None and first_output_name in outputs:
            tensor = outputs[first_output_name]
        elif outputs:
            tensor = outputs[next(iter(outputs))]
        else:
            return 0.0, None

        array = np.asarray(tensor, dtype=np.float32)
        if array.size == 0:
            return 0.0, None
        if array.size == 1:
            value = float(array.reshape(-1)[0])
            return (value if np.isfinite(value) else 0.0), None

        spatial = self._spatial_array(array)
        return float(spatial.max()), spatial

    def postprocess(self, outputs: dict[str, np.ndarray], meta: dict[str, Any]) -> AnomalyResult:
        """Post-process Anomalib outputs into a native anomaly result.

        Args:
            outputs (Dict[str, np.ndarray]): Raw model outputs
            meta (Dict[str, Any]): Meta data containing the original image shape

        Returns:
            AnomalyResult: Results with anomaly probability, label, map, mask, and optional boxes
        """
        labels, normal_id, anomaly_id = self._resolve_labels()
        target_shape = self._target_shape(meta)

        anomalib_keys = ("pred_score", "pred_label", "pred_mask", "anomaly_map")
        four_outputs = all(key in outputs for key in anomalib_keys)
        normalized = self._outputs_are_normalized(four_outputs=four_outputs)

        image_threshold = self._finite_param(self.params.image_threshold, 0.5)
        pixel_threshold = self._finite_param(self.params.pixel_threshold, 0.5)
        normalization_scale = self._finite_param(self.params.normalization_scale, 1.0)
        pixel_normalization_scale = self._finite_param(
            self._pixel_normalization_scale if self._pixel_normalization_scale is not None else normalization_scale,
            normalization_scale,
        )
        decision_threshold = float(
            np.clip(self._finite_param(self.params.confidence_threshold, 0.5), 0.0, 1.0),
        )

        if four_outputs:
            raw_score = self._finite_first(outputs["pred_score"])
            map_values = self._spatial_array(outputs["anomaly_map"])

            if normalized:
                p_anomaly = float(np.clip(raw_score, 0.0, 1.0))
                map_normalized = np.clip(map_values, 0.0, 1.0)
                mask_binary = (map_normalized >= decision_threshold).astype(np.uint8)
            else:
                p_anomaly = float(self._calibrate(raw_score, image_threshold, normalization_scale))
                map_normalized = self._calibrate(map_values, pixel_threshold, pixel_normalization_scale)
                mask_binary = (map_normalized >= decision_threshold).astype(np.uint8)
        else:
            if "pred_score" in outputs:
                raw_score = self._finite_first(outputs["pred_score"])
                map_values = self._spatial_array(outputs["anomaly_map"]) if "anomaly_map" in outputs else None
            else:
                raw_score, map_values = self._extract_single_output(outputs)
            if normalized:
                p_anomaly = float(np.clip(raw_score, 0.0, 1.0))
                map_normalized = None if map_values is None else np.clip(map_values, 0.0, 1.0)
            else:
                p_anomaly = float(self._calibrate(raw_score, image_threshold, normalization_scale))
                map_normalized = (
                    None
                    if map_values is None
                    else self._calibrate(map_values, pixel_threshold, pixel_normalization_scale)
                )
            mask_binary = None if map_normalized is None else (map_normalized >= decision_threshold).astype(np.uint8)

        p_anomaly = float(np.clip(p_anomaly, 0.0, 1.0)) if np.isfinite(p_anomaly) else 0.0
        anomaly_map = None if map_normalized is None else self._resize_anomaly_map(map_normalized, target_shape)
        pred_mask = None if mask_binary is None else self._resize_mask(mask_binary, target_shape)

        pred_boxes = None
        if pred_mask is not None and np.any(pred_mask):
            boxes = self._get_boxes(pred_mask)
            if boxes.size > 0:
                pred_boxes = boxes

        pred_label = labels[anomaly_id] if p_anomaly >= decision_threshold else labels[normal_id]

        return AnomalyResult(
            anomaly_map=anomaly_map,
            pred_boxes=pred_boxes,
            pred_label=pred_label,
            pred_mask=pred_mask,
            pred_score=p_anomaly,
        )
