# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Anomalib Configurator and recipes."""

from __future__ import annotations

from pathlib import Path

import pytest

from getitune.backend.anomalib.engine import AnomalibEngine
from getitune.backend.anomalib.models.anomaly import AnomalibAnomalyDetectionModel
from getitune.backend.anomalib.models.classification import AnomalibClassificationModel
from getitune.backend.anomalib.tools.configurator import Configurator
from getitune.types.label import LabelInfo

_RECIPE_DIR = Path(__file__).resolve().parents[5] / "src" / "getitune" / "recipe" / "classification" / "multi_class_cls"
_ANOMALY_RECIPE_DIR = Path(__file__).resolve().parents[5] / "src" / "getitune" / "recipe" / "anomaly_detection"


@pytest.mark.parametrize(
    ("recipe_name", "expected_model", "expected_epochs", "expected_batch"),
    [
        ("anomalib_padim", "Padim", 1, 32),
        ("anomalib_patchcore", "Patchcore", 1, 32),
        ("anomalib_efficient_ad", "EfficientAd", 10, 1),
    ],
)
def test_convert_recipe_defaults(
    recipe_name: str, expected_model: str, expected_epochs: int, expected_batch: int
) -> None:
    recipe_path = _RECIPE_DIR / f"{recipe_name}.yaml"
    config = Configurator.convert(recipe_path)

    assert config["backend"] == "anomalib"
    assert config["task"] == "MULTI_CLASS_CLS"
    assert config["model"]["class_path"] == (
        "getitune.backend.anomalib.models.classification.AnomalibClassificationModel"
    )
    assert config["model"]["init_args"]["model_name"] == expected_model
    assert config["model"]["init_args"]["pretrained"] is True
    assert config["model"]["init_args"]["imgsz"] == 256
    assert config["training"]["epochs"] == expected_epochs
    assert config["training"]["batch"] == expected_batch
    assert config["training"]["lr"] == pytest.approx(0.0001)
    assert config["max_epochs"] == expected_epochs
    assert config["export"]["format"] == "OPENVINO"
    assert config["export"]["precision"] == "FP32"
    assert config["export"]["confidence_threshold"] == 0.5
    assert config["data"]["input_size"] == [256, 256]
    assert config["data"]["tile_config"] == {"enable_tiler": False, "enable_adaptive_tiling": False}
    for subset in ("train_subset", "val_subset", "test_subset"):
        expected_subset_batch = expected_batch if subset == "train_subset" else 32
        assert config["data"][subset]["batch_size"] == expected_subset_batch
        assert config["data"][subset]["augmentations_gpu"] == []


def test_convert_applies_hyper_parameters(caplog: pytest.LogCaptureFixture) -> None:
    recipe_path = _RECIPE_DIR / "anomalib_padim.yaml"
    hyper_parameters = {
        "training": {
            "learning_rate": 0.01,
            "weight_decay": 0.02,
            "max_epochs": 7,
            "batch_size": 8,
            "num_workers": 3,
            "input_size_height": 320,
            "input_size_width": 280,
            "early_stopping": {"enable": True, "patience": 5},
            "scheduler": {"type": "cosine_annealing"},
            "gradient_clip": {"enable": True, "max_grad_norm": 1.5},
            "gradient_accumulation": {"enable": True, "batches": 2},
        }
    }
    with caplog.at_level("WARNING"):
        config = Configurator.convert(recipe_path, hyper_parameters)

    assert config["training"]["lr"] == pytest.approx(0.01)
    assert config["training"]["weight_decay"] == pytest.approx(0.02)
    assert config["training"]["epochs"] == 7
    assert config["training"]["batch"] == 8
    assert config["training"]["patience"] == 5
    assert config["training"]["gradient_clip_val"] == pytest.approx(1.5)
    assert config["training"]["accumulate_grad_batches"] == 2
    assert config["max_epochs"] == 7
    assert config["model"]["init_args"]["imgsz"] == 320
    assert config["data"]["input_size"] == [320, 280]
    for subset in ("train_subset", "val_subset", "test_subset"):
        assert config["data"][subset]["batch_size"] == 8
        assert config["data"][subset]["num_workers"] == 3
    assert "Scheduler settings" in caplog.text


def test_early_stopping_disable_sets_patience_zero() -> None:
    recipe_path = _RECIPE_DIR / "anomalib_padim.yaml"
    config = Configurator.convert(
        recipe_path,
        {"training": {"early_stopping": {"enable": False, "patience": 10}}},
    )
    assert config["training"]["patience"] == 0


def test_convert_rejects_wrong_backend(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "backend: lightning\ntask: MULTI_CLASS_CLS\nmodel:\n  class_path: foo.Bar\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expected backend 'anomalib'"):
        Configurator.convert(recipe)


def test_create_model_from_recipe() -> None:
    recipe_path = _RECIPE_DIR / "anomalib_padim.yaml"
    configurator = Configurator(data=Path("dummy"), model=recipe_path)
    label_info = LabelInfo(
        label_names=["Normal", "Anomaly"],
        label_ids=["0", "1"],
        label_groups=[["Normal", "Anomaly"]],
    )
    model = configurator.create_model(label_info)
    assert isinstance(model, AnomalibClassificationModel)
    assert model.model_name == "Padim"
    assert model.label_info == label_info
    assert model.imgsz == 256
    assert configurator.model is model


def test_create_model_accepts_int_label_info() -> None:
    recipe_path = _RECIPE_DIR / "anomalib_patchcore.yaml"
    configurator = Configurator(data=Path("dummy"), model=recipe_path)
    model = configurator.create_model(2)
    assert model.label_info.num_classes == 2
    assert model.model_name == "Patchcore"


def test_configurator_model_instance_and_create_engine(tmp_path: Path) -> None:
    model = AnomalibClassificationModel("EfficientAd", ["Normal", "Anomaly"])
    configurator = Configurator(
        data=tmp_path / "data",
        model=model,
        training={"lr": 0.001},
        export={"confidence_threshold": 0.6},
    )
    assert configurator.model is model
    assert configurator.model_config is None
    assert configurator.data_root == (tmp_path / "data").resolve()
    assert configurator.training["lr"] == pytest.approx(0.001)
    assert configurator.export["confidence_threshold"] == pytest.approx(0.6)

    engine = configurator.create_engine(model, data=tmp_path / "data", work_dir=tmp_path / "work", device="cpu")
    assert isinstance(engine, AnomalibEngine)
    assert engine.model is model
    assert engine.work_dir == (tmp_path / "work").resolve()


def test_configurator_rejects_unsupported_task() -> None:
    with pytest.raises(ValueError, match="Unsupported task"):
        Configurator(data=Path("dummy"), model="anomalib_padim", task="DETECTION")


def test_build_datamodule_from_classification_asset() -> None:
    asset_root = Path(__file__).resolve().parents[4] / "assets" / "classification_cifar10"
    if not asset_root.exists():
        pytest.skip(f"Classification test asset not found at {asset_root}")
    recipe_path = _RECIPE_DIR / "anomalib_padim.yaml"
    configurator = Configurator(data=asset_root, model=recipe_path, task="MULTI_CLASS_CLS")
    datamodule = configurator.build_datamodule()
    assert datamodule.label_info.num_classes > 0
    assert datamodule.input_size == (256, 256)
    assert datamodule.train_subset.batch_size == 32
    assert datamodule.val_subset.batch_size == 32
    assert datamodule.test_subset.batch_size == 32


@pytest.mark.parametrize(
    ("recipe_name", "expected_model", "expected_epochs", "expected_weight_decay", "expected_batch"),
    [
        ("anomalib_padim", "Padim", 1, 0.0001, 32),
        ("anomalib_patchcore", "Patchcore", 1, 0.0001, 32),
        ("anomalib_efficient_ad", "EfficientAd", 10, 0.00001, 1),
    ],
)
def test_convert_anomaly_recipe_defaults(
    recipe_name: str,
    expected_model: str,
    expected_epochs: int,
    expected_weight_decay: float,
    expected_batch: int,
) -> None:
    recipe_path = _ANOMALY_RECIPE_DIR / f"{recipe_name}.yaml"
    config = Configurator.convert(recipe_path)

    assert config["backend"] == "anomalib"
    assert config["task"] == "ANOMALY_DETECTION"
    assert config["model"]["class_path"] == ("getitune.backend.anomalib.models.anomaly.AnomalibAnomalyDetectionModel")
    assert config["model"]["init_args"]["model_name"] == expected_model
    assert config["model"]["init_args"]["pretrained"] is True
    assert config["model"]["init_args"]["imgsz"] == 256
    assert config["training"]["epochs"] == expected_epochs
    assert config["training"]["batch"] == expected_batch
    assert config["training"]["lr"] == pytest.approx(0.0001)
    assert config["training"]["weight_decay"] == pytest.approx(expected_weight_decay)
    assert config["max_epochs"] == expected_epochs
    assert config["export"]["format"] == "OPENVINO"
    assert config["export"]["precision"] == "FP32"
    assert config["data"]["input_size"] == [256, 256]
    assert config["data"]["tile_config"] == {"enable_tiler": False, "enable_adaptive_tiling": False}
    for subset in ("train_subset", "val_subset", "test_subset"):
        expected_subset_batch = expected_batch if subset == "train_subset" else 32
        assert config["data"][subset]["batch_size"] == expected_subset_batch
        assert config["data"][subset]["augmentations_gpu"] == []


def test_configure_and_create_native_anomaly_model() -> None:
    configurator = Configurator(
        data=Path("dummy"),
        model="anomalib_padim",
        task="ANOMALY_DETECTION",
    )
    assert configurator.task == "ANOMALY_DETECTION"
    label_info = LabelInfo(
        label_names=["Normal", "Anomaly"],
        label_ids=["0", "1"],
        label_groups=[["Normal", "Anomaly"]],
    )
    model = configurator.create_model(label_info)
    assert isinstance(model, AnomalibAnomalyDetectionModel)
    assert model.model_name == "Padim"
    assert model.task == "anomaly_detection"
    assert model.label_info == label_info
    assert model._export_parameters.task_type == "anomaly_detection"
    assert model._export_parameters.model_type == "AnomalibAnomalyDetection"

    engine = configurator.create_engine(model, data=Path("dummy"), work_dir=Path("work"), device="cpu")
    assert isinstance(engine, AnomalibEngine)
    assert engine.model is model


def test_anomaly_recipe_applies_hyper_parameters() -> None:
    recipe_path = _ANOMALY_RECIPE_DIR / "anomalib_efficient_ad.yaml"
    config = Configurator.convert(
        recipe_path,
        {
            "training": {
                "learning_rate": 0.002,
                "weight_decay": 0.003,
                "max_epochs": 4,
                "batch_size": 8,
                "input_size_height": 192,
                "input_size_width": 160,
            }
        },
    )
    assert config["training"]["lr"] == pytest.approx(0.002)
    assert config["training"]["weight_decay"] == pytest.approx(0.003)
    assert config["training"]["epochs"] == 4
    assert config["training"]["batch"] == 8
    assert config["model"]["init_args"]["imgsz"] == 192
    assert config["data"]["input_size"] == [192, 160]
    assert config["data"]["train_subset"]["batch_size"] == 8
