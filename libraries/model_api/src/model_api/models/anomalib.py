#
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
"""ModelAPI wrapper for Anomalib models exposed as binary classification.

This implements the Option A integration: Anomalib anomaly scores are calibrated into
an anomaly probability and returned as a standard two-class ``ClassificationResult``
with ``Normal`` and ``Anomaly`` (or user-provided) labels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from model_api.models.anomaly import AnomalyDetection
from model_api.models.parameters import ParameterRegistry
from model_api.models.result import ClassificationResult, Label

if TYPE_CHECKING:
    from model_api.adapters.inference_adapter import InferenceAdapter

_ANOMALY_LABEL_TOKENS = ("anomal", "defect", "bad", "abnormal")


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
