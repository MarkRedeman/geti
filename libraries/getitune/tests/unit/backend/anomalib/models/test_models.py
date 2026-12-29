# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Anomalib model wrappers and capability metadata."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from getitune.backend.anomalib.models.anomaly import AnomalibAnomalyDetectionModel
from getitune.backend.anomalib.models.base import AnomalibModel
from getitune.backend.anomalib.models.capabilities import (
    blocked_model_names,
    get_capabilities,
    get_model_class,
    supported_model_names,
)
from getitune.backend.anomalib.models.classification import AnomalibClassificationModel
from getitune.types.label import LabelInfo


class DummyArtifact:
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images


@pytest.mark.parametrize(
    ("requested", "expected_name"),
    [
        ("Padim", "Padim"),
        ("padim", "Padim"),
        ("PatchCore", "Patchcore"),
        ("patch_core", "Patchcore"),
        ("EfficientAd", "EfficientAd"),
        ("efficient_ad", "EfficientAd"),
        ("reverse_distillation", "ReverseDistillation"),
        ("super_add", "SuperADD"),
    ],
)
def test_capabilities_resolve_known_models(requested: str, expected_name: str) -> None:
    capabilities = get_capabilities(requested)
    assert capabilities.model_name == expected_name


@pytest.mark.parametrize("model_name", ["Padim", "padim", "Patchcore", "patchcore"])
def test_fit_models_are_one_class_fit_only(model_name: str) -> None:
    capabilities = get_capabilities(model_name)
    assert capabilities.learning_type == "one_class"
    assert capabilities.is_fit_only is True


@pytest.mark.parametrize(
    "model_name",
    ["EfficientAd", "Draem", "ReverseDistillation", "Fastflow", "Stfpm", "SuperADD", "Dinomaly"],
)
def test_trained_models_are_train_mode(model_name: str) -> None:
    capabilities = get_capabilities(model_name)
    assert capabilities.learning_type == "train"
    assert capabilities.is_fit_only is False


@pytest.mark.parametrize("blocked", ["winclip", "WinClip", "anomalydino", "anomaly_vfm", "vlm_ad", "foundad", "grdnet"])
def test_blocked_models_raise_actionable_error(blocked: str) -> None:
    with pytest.raises(ValueError, match="blocked"):
        get_capabilities(blocked)


def test_unknown_model_lists_supported() -> None:
    with pytest.raises(ValueError, match="Unknown anomalib model"):
        get_capabilities("not-a-model")
    assert "Padim" in supported_model_names()
    assert "WinClip" in blocked_model_names()


def test_get_model_class_without_anomalib_raises_actionable_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "anomalib", None)
    monkeypatch.setitem(sys.modules, "anomalib.models", None)
    monkeypatch.setitem(sys.modules, "anomalib.models.image", None)
    with pytest.raises(ImportError, match="anomalib"):
        get_model_class("Padim")


def test_wrapper_dispatches_label_info_types() -> None:
    from_labels = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    assert from_labels.label_info.label_names == ["Normal", "Anomaly"]
    assert from_labels.label_info.label_ids == ["0", "1"]

    from_int = AnomalibClassificationModel("Padim", 2)
    assert from_int.label_info.num_classes == 2

    info = LabelInfo(label_names=["good", "bad"], label_ids=["a", "b"], label_groups=[["good", "bad"]])
    from_info = AnomalibClassificationModel("Padim", info)
    assert from_info.label_info == info

    from_dict = AnomalibClassificationModel("Padim", info.as_dict())
    assert from_dict.label_info == info


def test_wrapper_exposes_capability_and_export_metadata() -> None:
    model = AnomalibClassificationModel("Patchcore", ["Normal", "Anomaly"], imgsz=128)
    assert model.learning_type == "one_class"
    assert model.is_fit_only is True
    assert model.imgsz == 128
    assert model.task == "classification"

    params = model.data_input_params
    assert params.input_size == (128, 128)
    assert params.mean == (0.0, 0.0, 0.0)
    assert params.std == (1.0, 1.0, 1.0)
    assert params.intensity_config is not None
    assert params.intensity_config.mode == "scale_to_unit"
    assert params.intensity_config.storage_dtype == "uint8"

    export_params = model._export_parameters
    assert export_params.model_type == "AnomalibClassification"
    assert export_params.task_type == "classification"
    assert export_params.confidence_threshold == 0.5
    assert export_params.multilabel is False
    assert export_params.nms_execute is False
    assert export_params.optimization_config == {}

    model._export_args = {"confidence_threshold": 0.7}
    assert model._export_parameters.confidence_threshold == 0.7


def test_build_module_uses_model_configure_pre_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preprocessor_sizes: list[tuple[int, int]] = []

    class FakeModel:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        @classmethod
        def configure_pre_processor(cls, image_size: tuple[int, int]) -> object:
            preprocessor_sizes.append(image_size)
            return "model-preprocessor"

    monkeypatch.setattr(
        "getitune.backend.anomalib.models.base.get_model_class",
        lambda _model_name: FakeModel,
    )
    model = AnomalibClassificationModel("EfficientAd", ["Normal", "Anomaly"], imgsz=64)

    module = model.module

    assert preprocessor_sizes == [(64, 64)]
    assert module.kwargs["pre_processor"] == "model-preprocessor"


def test_wrapper_normal_and_anomaly_indices() -> None:
    model = AnomalibClassificationModel("Padim", ["Anomaly", "Normal"])
    assert model.normal_index == 1
    assert model.anomaly_index == 0


def test_explicit_data_input_params_dict_uses_defaults_for_missing_values() -> None:
    model = AnomalibClassificationModel(
        "Padim",
        ["Normal", "Anomaly"],
        data_input_params={"input_size": [64, 64], "mean": None, "std": None},
    )
    params = model.data_input_params
    assert params.input_size == (64, 64)
    assert params.mean == (0.0, 0.0, 0.0)
    assert params.std == (1.0, 1.0, 1.0)


def test_extract_thresholds_reads_post_processor_buffers() -> None:
    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    fake_module = SimpleNamespace(
        post_processor=SimpleNamespace(
            _image_threshold=torch.tensor(0.7),
            _pixel_threshold=torch.tensor(0.6),
            image_min=torch.tensor(1.0),
            image_max=torch.tensor(4.0),
            pixel_min=torch.tensor(0.0),
            pixel_max=torch.tensor(2.0),
        )
    )
    thresholds = model.extract_thresholds(fake_module)
    assert thresholds["image_threshold"] == pytest.approx(0.7)
    assert thresholds["pixel_threshold"] == pytest.approx(0.6)
    assert thresholds["normalization_scale"] == pytest.approx(3.0)
    assert thresholds["pixel_normalization_scale"] == pytest.approx(2.0)


def test_extract_thresholds_falls_back_on_nan_and_zero_range() -> None:
    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    nan = torch.tensor(float("nan"))
    fake_module = SimpleNamespace(
        post_processor=SimpleNamespace(
            _image_threshold=nan,
            _pixel_threshold=nan,
            image_min=torch.tensor(2.0),
            image_max=torch.tensor(2.0),
            pixel_min=nan,
            pixel_max=nan,
        )
    )
    thresholds = model.extract_thresholds(fake_module)
    assert thresholds["image_threshold"] == pytest.approx(0.5)
    assert thresholds["pixel_threshold"] == pytest.approx(0.5)
    assert thresholds["normalization_scale"] == pytest.approx(1.0)
    assert thresholds["pixel_normalization_scale"] == pytest.approx(1.0)


def test_load_checkpoint_uses_anomalib_load_from_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    class FakeAnomalibModelClass:
        @classmethod
        def load_from_checkpoint(cls, path: str, **kwargs: object) -> object:
            calls.append({"path": path, **kwargs})
            return SimpleNamespace(forward=lambda x: x)

    def fake_get_model_class(_model_name: str) -> type:
        return FakeAnomalibModelClass

    monkeypatch.setattr(
        "getitune.backend.anomalib.models.base.get_model_class",
        fake_get_model_class,
    )
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"fake")

    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    metrics_calls: list[object] = []
    monkeypatch.setattr(model, "_ensure_validation_metrics", lambda module: metrics_calls.append(module))
    model.load_checkpoint(checkpoint)

    assert calls == [{"path": str(checkpoint), "map_location": "cpu", "weights_only": False}]
    assert len(metrics_calls) == 1


def test_load_checkpoint_handles_torch_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_get_model_class(_model_name: str) -> type:
        msg = "get_model_class should not be called for a torch artifact"
        raise AssertionError(msg)

    monkeypatch.setattr(
        "getitune.backend.anomalib.models.base.get_model_class",
        fail_get_model_class,
    )
    artifact_path = tmp_path / "model.pt"
    torch.save({"model": DummyArtifact()}, artifact_path)

    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    model.load_checkpoint(artifact_path)
    assert isinstance(model.module, DummyArtifact)


def test_load_checkpoint_missing_file_raises() -> None:
    model = AnomalibModel("Padim", ["Normal", "Anomaly"])
    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        model.load_checkpoint("/nonexistent/model.ckpt")


def test_native_anomaly_wrapper_task_and_export_metadata() -> None:
    model = AnomalibAnomalyDetectionModel("Patchcore", ["Normal", "Anomaly"], imgsz=128)
    assert model.task == "anomaly_detection"
    assert model.learning_type == "one_class"

    params = model._export_parameters
    assert params.model_type == "AnomalibAnomalyDetection"
    assert params.task_type == "anomaly_detection"
    assert params.confidence_threshold == pytest.approx(0.5)
    assert params.multilabel is None
    assert params.nms_execute is False
    assert params.optimization_config == {}

    model._export_args = {"confidence_threshold": 0.7}
    assert model._export_parameters.confidence_threshold == pytest.approx(0.7)


def test_native_anomaly_wrapper_rejects_non_two_labels() -> None:
    with pytest.raises(ValueError, match="exactly two labels"):
        AnomalibAnomalyDetectionModel("Padim", ["Normal", "Anomaly", "Other"])
    with pytest.raises(ValueError, match="exactly two labels"):
        AnomalibAnomalyDetectionModel("Padim", ["Normal"])
    with pytest.raises(ValueError, match=r"ordered \[normal, anomaly\]"):
        AnomalibAnomalyDetectionModel("Padim", ["Anomaly", "Normal"])


def test_native_anomaly_exporter_metadata_uses_anomaly_task() -> None:
    model = AnomalibAnomalyDetectionModel("Padim", ["Normal", "Anomaly"])
    model._module = SimpleNamespace(
        post_processor=SimpleNamespace(
            _image_threshold=torch.tensor(0.7),
            _pixel_threshold=torch.tensor(0.6),
            image_min=torch.tensor(0.0),
            image_max=torch.tensor(2.0),
            enable_normalization=True,
        )
    )
    exporter = model._exporter
    metadata = exporter.metadata
    assert metadata[("model_info", "model_type")] == "AnomalibAnomalyDetection"
    assert metadata[("model_info", "task_type")] == "anomaly_detection"
    assert metadata[("model_info", "anomalib_task")] == "anomaly_detection"
    assert metadata[("model_info", "anomalib_outputs_normalized")] == "True"
    assert float(metadata[("model_info", "anomalib_image_threshold")]) == pytest.approx(0.7)
    assert float(metadata[("model_info", "anomalib_pixel_threshold")]) == pytest.approx(0.6)
    assert float(metadata[("model_info", "anomalib_normalization_scale")]) == pytest.approx(2.0)


def test_ensure_validation_metrics_native_adds_image_and_pixel_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, object]] = []

    class FakeMetric(torch.nn.Module):
        def __init__(self, **kwargs: object) -> None:
            super().__init__()
            self.kwargs = kwargs
            created.append(kwargs)

    anomalib_module = ModuleType("anomalib")
    metrics_module = ModuleType("anomalib.metrics")
    metrics_module.__dict__["AUROC"] = FakeMetric
    anomalib_module.__dict__["metrics"] = metrics_module
    monkeypatch.setitem(sys.modules, "anomalib", anomalib_module)
    monkeypatch.setitem(sys.modules, "anomalib.metrics", metrics_module)

    model = AnomalibAnomalyDetectionModel("Padim", ["Normal", "Anomaly"])
    evaluator = SimpleNamespace(val_metrics=None)
    model._ensure_validation_metrics(SimpleNamespace(evaluator=evaluator))

    assert len(evaluator.val_metrics) == 2
    prefixes = {entry.get("prefix") for entry in created}
    assert prefixes == {"image_", "pixel_"}
    assert any(entry.get("fields") == ["pred_score", "gt_label"] for entry in created)
    assert any(entry.get("fields") == ["anomaly_map", "gt_mask"] for entry in created)


def test_ensure_validation_metrics_leaves_existing_metrics_untouched() -> None:
    model = AnomalibAnomalyDetectionModel("Padim", ["Normal", "Anomaly"])
    existing = [object()]
    evaluator = SimpleNamespace(val_metrics=existing)
    model._ensure_validation_metrics(SimpleNamespace(evaluator=evaluator))
    assert evaluator.val_metrics is existing

    classification_model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    evaluator_no_metrics = SimpleNamespace(val_metrics=None)
    classification_model._ensure_validation_metrics(SimpleNamespace(evaluator=evaluator_no_metrics))
    assert len(evaluator_no_metrics.val_metrics) == 1


def test_sanitize_classification_evaluator_drops_mask_metrics() -> None:
    from anomalib.metrics import AUROC, F1Score

    image_metric = AUROC(fields=["pred_score", "gt_label"], prefix="image_")
    pixel_metric = AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_")
    mask_f1 = F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_")
    evaluator = SimpleNamespace(val_metrics=[image_metric, pixel_metric], test_metrics=[image_metric, mask_f1])
    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])

    model._sanitize_classification_evaluator(SimpleNamespace(evaluator=evaluator))

    assert list(evaluator.val_metrics) == [image_metric]
    assert list(evaluator.test_metrics) == [image_metric]
