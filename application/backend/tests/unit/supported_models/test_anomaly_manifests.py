# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest
from pydantic import ValidationError

from app.models import TaskType
from app.models.model_manifest import ModelManifest, TimmPretrainedWeights
from app.services.model_manifest_service import ModelManifestService
from app.supported_models.model_recommendations import RECOMMENDED_MODEL_ARCHITECTURES, ModelArchitectureCategory

ANOMALY_MANIFESTS = {
    "anomaly-detection-anomalib-padim": {
        "name": "Anomalib PaDiM",
        "max_epochs": 1,
        "batch_size": 32,
        "weight_decay": 0.0001,
    },
    "anomaly-detection-anomalib-patchcore": {
        "name": "Anomalib PatchCore",
        "max_epochs": 1,
        "batch_size": 32,
        "weight_decay": 0.0001,
    },
    "anomaly-detection-anomalib-efficient-ad": {
        "name": "Anomalib EfficientAd",
        "max_epochs": 10,
        "batch_size": 1,
        "weight_decay": 0.00001,
    },
    "anomaly-detection-anomalib-stfpm": {
        "name": "Anomalib STFPM",
        "max_epochs": 10,
        "batch_size": 32,
        "weight_decay": 0.0001,
    },
    "anomaly-detection-anomalib-reverse-distillation": {
        "name": "Anomalib Reverse Distillation",
        "max_epochs": 10,
        "batch_size": 16,
        "weight_decay": 0.0001,
    },
    "anomaly-detection-anomalib-fastflow": {
        "name": "Anomalib FastFlow",
        "max_epochs": 10,
        "batch_size": 32,
        "weight_decay": 0.0001,
    },
    "anomaly-detection-anomalib-cfa": {
        "name": "Anomalib CFA",
        "max_epochs": 10,
        "batch_size": 32,
        "weight_decay": 0.0001,
    },
    "anomaly-detection-anomalib-uflow": {
        "name": "Anomalib U-Flow",
        "max_epochs": 10,
        "batch_size": 16,
        "weight_decay": 0.0001,
    },
    "anomaly-detection-anomalib-ganomaly": {
        "name": "Anomalib GANomaly",
        "max_epochs": 10,
        "batch_size": 16,
        "weight_decay": 0.00001,
    },
    "anomaly-detection-anomalib-supersimplenet": {
        "name": "Anomalib SuperSimpleNet",
        "max_epochs": 10,
        "batch_size": 16,
        "weight_decay": 0.0001,
    },
}

DIRECT_LINK_WEIGHTS = {
    "source": "direct_link",
    "url": "https://example.com/weights.pt",
    "sha_sum": "0" * 64,
}


def _manifest_data(manifest_id: str) -> dict[str, Any]:
    manifest = ModelManifestService.get_model_manifests()[manifest_id]
    return manifest.model_dump(mode="json")


class TestAnomalyDetectionManifests:
    @pytest.mark.parametrize("manifest_id, expected", ANOMALY_MANIFESTS.items())
    def test_manifest_loads_with_expected_contract(self, manifest_id: str, expected: dict) -> None:
        manifests = ModelManifestService.get_model_manifests()
        assert manifest_id in manifests

        manifest = manifests[manifest_id]
        assert manifest.id == manifest_id
        assert manifest.name == expected["name"]
        assert manifest.task == TaskType.ANOMALY_DETECTION
        assert "anomaly" in manifest.description.lower()
        assert "pixel" in manifest.description.lower()
        assert isinstance(manifest.pretrained_weights, TimmPretrainedWeights)
        assert manifest.license.name == "Apache 2.0"
        assert manifest.capabilities.xai is False
        assert manifest.capabilities.tiling is False
        assert manifest.stats.gigaflops > 0
        assert manifest.stats.trainable_parameters > 0
        assert manifest.stats.benchmark_metrics.image_auroc is None
        assert manifest.stats.benchmark_metrics.pixel_auroc is None
        assert manifest.hyperparameters.training.max_epochs == expected["max_epochs"]
        assert manifest.hyperparameters.training.batch_size == expected["batch_size"]
        assert manifest.hyperparameters.training.learning_rate == 0.0001
        assert manifest.hyperparameters.training.weight_decay == expected["weight_decay"]
        assert manifest.hyperparameters.training.early_stopping.enable is False
        assert manifest.hyperparameters.training.input_size_height == 256
        assert manifest.hyperparameters.training.input_size_width == 256

    def test_all_and_only_expected_anomaly_manifests_are_present(self) -> None:
        manifests = ModelManifestService.get_model_manifests()
        anomaly_ids = {
            model_id for model_id, manifest in manifests.items() if manifest.task == TaskType.ANOMALY_DETECTION
        }
        assert anomaly_ids == set(ANOMALY_MANIFESTS)


class TestAnomalyBenchmarkMetricsValidation:
    def test_timm_anomaly_manifest_allows_empty_metrics(self) -> None:
        manifest = ModelManifestService.get_model_manifest_by_id("anomaly-detection-anomalib-padim")
        assert manifest.stats.benchmark_metrics.image_auroc is None
        assert manifest.stats.benchmark_metrics.pixel_auroc is None

    def test_direct_link_anomaly_requires_image_auroc(self) -> None:
        data = _manifest_data("anomaly-detection-anomalib-padim")
        data["pretrained_weights"] = DIRECT_LINK_WEIGHTS
        data["stats"]["benchmark_metrics"] = {}

        with pytest.raises(ValidationError, match="image_auroc"):
            ModelManifest.model_validate(data)

    def test_direct_link_anomaly_accepts_anomaly_metrics(self) -> None:
        data = _manifest_data("anomaly-detection-anomalib-padim")
        data["pretrained_weights"] = DIRECT_LINK_WEIGHTS
        data["stats"]["benchmark_metrics"] = {
            "image_auroc": 98.5,
            "pixel_auroc": 97.2,
            "image_f1": 95.0,
            "pixel_f1": 93.4,
        }

        manifest = ModelManifest.model_validate(data)
        assert manifest.stats.benchmark_metrics.image_auroc == 98.5
        assert manifest.stats.benchmark_metrics.pixel_auroc == 97.2

    @pytest.mark.parametrize(
        "metric_name, value",
        [
            ("imagenet_top1_accuracy", 80.0),
            ("imagenet_top5_accuracy", 95.0),
            ("coco_map_50_95", 40.0),
            ("coco_map_50", 60.0),
        ],
    )
    def test_anomaly_rejects_non_anomaly_metrics(self, metric_name: str, value: float) -> None:
        data = _manifest_data("anomaly-detection-anomalib-padim")
        data["stats"]["benchmark_metrics"] = {metric_name: value}

        with pytest.raises(ValidationError, match="anomaly detection"):
            ModelManifest.model_validate(data)

    @pytest.mark.parametrize(
        "metric_name, value",
        [
            ("image_auroc", 95.0),
            ("pixel_auroc", 95.0),
            ("image_f1", 95.0),
            ("pixel_f1", 95.0),
        ],
    )
    def test_classification_rejects_anomaly_metrics(self, metric_name: str, value: float) -> None:
        data = _manifest_data("image-classification-anomalib-padim")
        data["stats"]["benchmark_metrics"] = {metric_name: value}

        with pytest.raises(ValidationError, match="classification"):
            ModelManifest.model_validate(data)

    def test_detection_rejects_anomaly_metrics(self) -> None:
        data = _manifest_data("object-detection-atss-mobilenet-v2")
        data["stats"]["benchmark_metrics"]["image_auroc"] = 95.0

        with pytest.raises(ValidationError, match="anomaly detection"):
            ModelManifest.model_validate(data)


class TestAnomalyRecommendations:
    def test_recommendations_reference_anomaly_manifests(self) -> None:
        manifests = ModelManifestService.get_model_manifests()
        recommendations = RECOMMENDED_MODEL_ARCHITECTURES[TaskType.ANOMALY_DETECTION]

        assert recommendations == {
            ModelArchitectureCategory.BALANCE: "anomaly-detection-anomalib-padim",
            ModelArchitectureCategory.ACCURACY: "anomaly-detection-anomalib-patchcore",
            ModelArchitectureCategory.SPEED: "anomaly-detection-anomalib-efficient-ad",
        }
        for model_id in recommendations.values():
            assert model_id in manifests
