# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import yaml

from getitune.backend.libreyolo.data.materializer import materialize_dataset
from getitune.backend.libreyolo.tools.configurator import Configurator

RECIPE_DIR = Path(__file__).parents[4] / "src" / "getitune" / "recipe"
ASSETS = Path(__file__).resolve().parents[3] / "assets"


def test_materialize_detection_dataset(tmp_path: Path) -> None:
    recipe = RECIPE_DIR / "detection" / "libreyolo26_n.yaml"
    configurator = Configurator(data=ASSETS / "detection_coco", model=recipe, task="DETECTION")
    datamodule = configurator.build_datamodule()
    data_yaml = materialize_dataset(datamodule, datamodule.task, tmp_path / "dataset")
    assert data_yaml.is_file()
    config = yaml.safe_load(data_yaml.read_text())
    assert config["nc"] == len(datamodule.label_info.label_names)
    assert len(config["names"]) == config["nc"]
    assert config["train"] == "images/train"
    assert config["val"] == "images/val"
    images = list((tmp_path / "dataset" / "images" / "train").glob("*.png"))
    labels = list((tmp_path / "dataset" / "labels" / "train").glob("*.txt"))
    assert images
    assert len(images) == len(labels)
    label_lines = [line for p in labels for line in p.read_text().splitlines() if line.strip()]
    assert label_lines
    parts = label_lines[0].split()
    assert len(parts) == 5
    assert 0 <= float(parts[1]) <= 1
    assert 0 <= float(parts[2]) <= 1


def test_materialize_instance_segmentation_dataset(tmp_path: Path) -> None:
    recipe = RECIPE_DIR / "instance_segmentation" / "libreyolo26_n_seg.yaml"
    configurator = Configurator(data=ASSETS / "instance_segmentation_coco", model=recipe, task="INSTANCE_SEGMENTATION")
    datamodule = configurator.build_datamodule()
    data_yaml = materialize_dataset(datamodule, datamodule.task, tmp_path / "seg")
    assert data_yaml.is_file()
    labels = list((tmp_path / "seg" / "labels" / "train").glob("*.txt"))
    assert labels
    polygon_rows = [line for p in labels for line in p.read_text().splitlines() if len(line.split()) > 5]
    assert polygon_rows


def test_materialize_semantic_dataset(tmp_path: Path) -> None:
    recipe = RECIPE_DIR / "semantic_segmentation" / "libreyolo_segformer_b0.yaml"
    configurator = Configurator(data=ASSETS / "segmentation_pets", model=recipe, task="SEMANTIC_SEGMENTATION")
    datamodule = configurator.build_datamodule()
    data_yaml = materialize_dataset(datamodule, datamodule.task, tmp_path / "sem")
    assert data_yaml.is_file()
    config = yaml.safe_load(data_yaml.read_text())
    assert config["masks_dir"] == "masks"
    assert config["nc"] == len(datamodule.label_info.label_names)
    images = list((tmp_path / "sem" / "images" / "train").glob("*.png"))
    masks = list((tmp_path / "sem" / "masks" / "train").glob("*.png"))
    assert images
    assert len(images) == len(masks)


def test_materialize_classification_dataset(tmp_path: Path) -> None:
    recipe = RECIPE_DIR / "classification" / "multi_class_cls" / "libreyolo26_n_cls.yaml"
    configurator = Configurator(data=ASSETS / "classification_cifar10", model=recipe, task="MULTI_CLASS_CLS")
    datamodule = configurator.build_datamodule()
    root = materialize_dataset(datamodule, datamodule.task, tmp_path / "cls")
    assert root == tmp_path / "cls"
    class_dirs = sorted((root / "train").iterdir())
    assert class_dirs
    assert all(d.is_dir() for d in class_dirs)
    assert list((root / "val").iterdir())
    assert list((root / "train").rglob("*.png"))
