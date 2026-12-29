# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from app.models import TaskType
from app.models.model_manifest import TimmPretrainedWeights
from app.services.model_manifest_service import ModelManifestService

ANOMALIB_MANIFESTS = {
    "image-classification-anomalib-padim": {"name": "Anomalib PaDiM", "max_epochs": 1, "batch_size": 32},
    "image-classification-anomalib-patchcore": {"name": "Anomalib PatchCore", "max_epochs": 1, "batch_size": 32},
    "image-classification-anomalib-efficient-ad": {"name": "Anomalib EfficientAd", "max_epochs": 10, "batch_size": 1},
    "image-classification-anomalib-stfpm": {"name": "Anomalib STFPM", "max_epochs": 10, "batch_size": 32},
    "image-classification-anomalib-reverse-distillation": {
        "name": "Anomalib Reverse Distillation",
        "max_epochs": 10,
        "batch_size": 16,
    },
    "image-classification-anomalib-fastflow": {"name": "Anomalib FastFlow", "max_epochs": 10, "batch_size": 32},
    "image-classification-anomalib-cfa": {"name": "Anomalib CFA", "max_epochs": 10, "batch_size": 32},
    "image-classification-anomalib-uflow": {"name": "Anomalib U-Flow", "max_epochs": 10, "batch_size": 16},
    "image-classification-anomalib-ganomaly": {"name": "Anomalib GANomaly", "max_epochs": 10, "batch_size": 16},
    "image-classification-anomalib-supersimplenet": {
        "name": "Anomalib SuperSimpleNet",
        "max_epochs": 10,
        "batch_size": 16,
    },
}


class TestAnomalibManifests:
    @pytest.mark.parametrize("manifest_id, expected", ANOMALIB_MANIFESTS.items())
    def test_manifest_loads_with_expected_contract(self, manifest_id: str, expected: dict) -> None:
        manifests = ModelManifestService.get_model_manifests()
        assert manifest_id in manifests

        manifest = manifests[manifest_id]
        assert manifest.id == manifest_id
        assert manifest.name == expected["name"]
        assert manifest.task == TaskType.CLASSIFICATION
        assert "Normal" in manifest.description
        assert "Anomaly" in manifest.description
        assert isinstance(manifest.pretrained_weights, TimmPretrainedWeights)
        assert manifest.license.name == "Apache 2.0"
        assert manifest.capabilities.xai is False
        assert manifest.capabilities.tiling is False
        assert manifest.stats.gigaflops > 0
        assert manifest.stats.trainable_parameters > 0
        assert manifest.stats.benchmark_metrics.imagenet_top1_accuracy is None
        assert manifest.hyperparameters.training.max_epochs == expected["max_epochs"]
        assert manifest.hyperparameters.training.batch_size == expected["batch_size"]
        assert manifest.hyperparameters.training.input_size_height == 256
        assert manifest.hyperparameters.training.input_size_width == 256

    def test_all_anomalib_manifests_are_present(self) -> None:
        manifests = ModelManifestService.get_model_manifests()
        assert set(ANOMALIB_MANIFESTS).issubset(manifests)
