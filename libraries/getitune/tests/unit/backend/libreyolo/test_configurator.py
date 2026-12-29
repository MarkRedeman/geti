# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import pytest

from getitune import TaskType
from getitune.backend.libreyolo.tools.configurator import Configurator

RECIPE_DIR = Path(__file__).parents[4] / "src" / "getitune" / "recipe"


@pytest.mark.parametrize(
    "recipe_path",
    [
        "detection/libreyolo26_n.yaml",
        "detection/libreyolo9_t.yaml",
        "detection/libreyolo_rtmdet_s.yaml",
        "detection/libreyolo_picodet_s.yaml",
        "detection/libreyolo_ppyoloe_s.yaml",
        "instance_segmentation/libreyolo26_n_seg.yaml",
        "classification/multi_class_cls/libreyolo26_n_cls.yaml",
        "semantic_segmentation/libreyolo_segformer_b0.yaml",
    ],
)
def test_libreyolo_recipes_are_valid(recipe_path: str) -> None:
    config = Configurator.convert(RECIPE_DIR / recipe_path)
    assert config["backend"] == "libreyolo"
    assert "model" in config
    assert "data" in config


def test_convert_recipe_applies_hyperparameters() -> None:
    recipe = RECIPE_DIR / "detection" / "libreyolo26_n.yaml"
    config = Configurator.convert(
        recipe,
        {
            "training": {
                "learning_rate": 0.001,
                "max_epochs": 5,
                "batch_size": 4,
                "weight_decay": 0.01,
                "gradient_clip": {"enable": True, "max_grad_norm": 3.0},
                "early_stopping": {"enable": True, "patience": 2},
                "scheduler": {"warmup": {"enable": False}},
            }
        },
    )
    assert config["backend"] == "libreyolo"
    assert config["task"] == "DETECTION"
    training = config["training"]
    assert training["lr0"] == 0.001
    assert training["epochs"] == 5
    assert training["batch"] == 4
    assert training["weight_decay"] == 0.01
    assert training["clip_max_norm"] == 3.0
    assert training["patience"] == 2
    assert training["warmup_epochs"] == 0.0
    assert config["max_epochs"] == 5
    assert config["data"]["train_subset"]["batch_size"] == 4


def test_configurator_builds_datamodule_and_model(tmp_path: Path) -> None:
    from libreyolo import LibreYOLO26

    root = tmp_path / "model"
    root.mkdir()
    scratch = LibreYOLO26._from_scratch(size="n", nb_classes=2, task="detect", device="cpu")
    scratch.names = {0: "cat", 1: "dog"}
    ckpt = root / "LibreYOLO26n.pt"
    scratch.save(str(ckpt))

    recipe = RECIPE_DIR / "detection" / "libreyolo26_n.yaml"
    data_root = Path(__file__).parents[2].parent / "assets" / "detection_coco"
    # tests/assets relative to libraries/getitune/tests
    data_root = Path(__file__).resolve().parents[3] / "assets" / "detection_coco"
    configurator = Configurator(data=data_root, model=recipe, task=TaskType.DETECTION)
    datamodule = configurator.build_datamodule()
    assert datamodule.task == TaskType.DETECTION
    model = configurator.create_model(datamodule.label_info, weights_path=ckpt)
    assert model.model_name == "LibreYOLO26n.pt"
    engine = configurator.create_engine(model=model, work_dir=tmp_path / "work")
    assert engine.backend_name == "libreyolo"
    assert engine.best_checkpoint is None
