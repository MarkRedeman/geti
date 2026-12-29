# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the native anomaly detection Anomalib engine path."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from PIL import Image

from getitune.backend.anomalib.data.materializer import MaterializedDataset
from getitune.backend.anomalib.engine import AnomalibEngine
from getitune.backend.anomalib.models.anomaly import AnomalibAnomalyDetectionModel
from getitune.data.module import DataModule
from getitune.types.label import LabelInfo


def _label_info(names: list[str] | None = None) -> LabelInfo:
    labels = names or ["Normal", "Anomaly"]
    return LabelInfo(label_names=labels, label_ids=[str(i) for i in range(len(labels))], label_groups=[labels])


def _materialized(tmp_path: Path) -> MaterializedDataset:
    root = tmp_path / "work" / "anomalib-dataset"
    paths = {
        "train_good": root / "train" / "good",
        "train_bad": root / "train" / "bad",
        "val_good": root / "val" / "good",
        "val_bad": root / "val" / "bad",
        "test_good": root / "test" / "good",
        "test_bad": root / "test" / "bad",
        "ground_truth_val_bad": root / "ground_truth" / "val" / "bad",
        "ground_truth_test_bad": root / "ground_truth" / "test" / "bad",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return MaterializedDataset(
        root=root,
        train_good=paths["train_good"],
        train_bad=paths["train_bad"],
        val_good=paths["val_good"],
        val_bad=paths["val_bad"],
        test_good=paths["test_good"],
        test_bad=paths["test_bad"],
        label_names=("Normal", "Anomaly"),
        normal_index=0,
        anomaly_index=1,
        counts={"train_good": 1, "val_good": 1, "val_bad": 1, "test_good": 1, "test_bad": 1},
        ground_truth_val_bad=paths["ground_truth_val_bad"],
        ground_truth_test_bad=paths["ground_truth_test_bad"],
    )


def _fake_datamodule() -> DataModule:
    datamodule = MagicMock(spec=DataModule)
    datamodule.input_intensity_config = None
    datamodule.label_info = _label_info()
    datamodule.setup = MagicMock()
    return cast("DataModule", datamodule)


class FakeInnerModel:
    def __init__(self, scores: list[float], anomaly_maps: list[torch.Tensor] | None = None) -> None:
        self.scores = torch.tensor(scores, dtype=torch.float32)
        self.anomaly_maps = anomaly_maps

    def __call__(self, images: torch.Tensor) -> dict[str, Any]:
        batch_size = int(images.shape[0])
        anomaly_map: torch.Tensor | None = None
        if self.anomaly_maps is not None:
            anomaly_map = torch.stack(self.anomaly_maps[:batch_size])
        return {
            "pred_score": self.scores[:batch_size],
            "anomaly_map": anomaly_map,
        }


class FakeNativeModule:
    def __init__(self, scores: list[float], anomaly_maps: list[torch.Tensor] | None = None) -> None:
        self.model = FakeInnerModel(scores, anomaly_maps)
        self.pre_processor = None
        self.post_processor = SimpleNamespace(
            _image_threshold=torch.tensor(0.5),
            _pixel_threshold=torch.tensor(0.6),
            image_min=torch.tensor(0.0),
            image_max=torch.tensor(1.0),
            pixel_min=torch.tensor(0.0),
            pixel_max=torch.tensor(1.0),
        )

    def eval(self) -> FakeNativeModule:
        return self


def _make_map(value: float, shape: tuple[int, int] = (8, 8)) -> torch.Tensor:
    tensor = torch.zeros(shape, dtype=torch.float32)
    tensor[: shape[0] // 2, : shape[1] // 2] = value
    return tensor


def _make_engine(
    tmp_path: Path,
    *,
    scores: list[float],
    anomaly_maps: list[torch.Tensor] | None = None,
) -> tuple[AnomalibEngine, Any, AnomalibAnomalyDetectionModel]:
    datamodule = _fake_datamodule()
    model = AnomalibAnomalyDetectionModel("Padim", ["Normal", "Anomaly"])
    model._module = FakeNativeModule(scores, anomaly_maps)
    engine = AnomalibEngine(model=model, data=datamodule, work_dir=tmp_path / "work", device="cpu")
    return engine, datamodule, model


class CollectAnomalyMetric:
    def __init__(self) -> None:
        self.preds: torch.Tensor | None = None
        self.target: torch.Tensor | None = None
        self.pred_masks: list[torch.Tensor] | None = None
        self.target_masks: list[torch.Tensor] | None = None

    def to(self, device: torch.device) -> CollectAnomalyMetric:
        del device
        return self

    def update(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        pred_masks: list[torch.Tensor] | None = None,
        target_masks: list[torch.Tensor] | None = None,
    ) -> None:
        self.preds = preds.detach().clone()
        self.target = target.detach().clone()
        self.pred_masks = [mask.detach().clone() for mask in pred_masks] if pred_masks is not None else None
        self.target_masks = [mask.detach().clone() for mask in target_masks] if target_masks is not None else None

    def compute(self) -> dict[str, torch.Tensor]:
        return {
            "image_auroc": torch.tensor(0.9),
            "image_f1": torch.tensor(0.8),
            "image_accuracy": torch.tensor(0.85),
            "pixel_auroc": torch.tensor(0.7),
            "pixel_f1": torch.tensor(0.6),
        }


def test_test_native_metric_receives_probabilities_masks_and_targets(tmp_path: Path) -> None:
    maps = [_make_map(0.0), _make_map(1.0)]
    engine, datamodule, model = _make_engine(tmp_path, scores=[0.25, 0.75], anomaly_maps=maps)
    target_masks = [
        torch.zeros((1, 8, 8), dtype=torch.uint8),
        torch.ones((1, 8, 8), dtype=torch.uint8),
    ]
    datamodule.test_dataloader.return_value = [
        SimpleNamespace(
            images=torch.zeros(2, 3, 8, 8),
            labels=[torch.tensor(0), torch.tensor(1)],
            masks=target_masks,
            imgs_info=None,
        )
    ]
    metric_obj = CollectAnomalyMetric()
    metric_calls: list[LabelInfo] = []

    def metric_callable(label_info: LabelInfo) -> CollectAnomalyMetric:
        metric_calls.append(label_info)
        return metric_obj

    progress_values: list[float] = []
    progress_callback = SimpleNamespace(
        _on_progress_update=lambda value: progress_values.append(value),
        _min_p=0.0,
        _max_p=100.0,
    )

    results = engine.test(metric=metric_callable, callbacks=[progress_callback])

    datamodule.setup.assert_called_once_with("test")
    assert metric_calls == [model.label_info]
    assert metric_obj.preds is not None
    assert torch.allclose(metric_obj.preds, torch.tensor([0.25, 0.75]), atol=1e-6)
    assert metric_obj.target is not None
    assert metric_obj.target.tolist() == [0, 1]
    assert metric_obj.pred_masks is not None
    assert len(metric_obj.pred_masks) == 2
    assert all(mask.shape == (8, 8) for mask in metric_obj.pred_masks)
    assert all(mask.dtype == torch.bool for mask in metric_obj.pred_masks)
    assert int(metric_obj.pred_masks[0].sum().item()) == 0
    assert int(metric_obj.pred_masks[1].sum().item()) == 16
    assert metric_obj.target_masks is not None
    assert [mask.shape for mask in metric_obj.target_masks] == [torch.Size([8, 8]), torch.Size([8, 8])]
    assert all(mask.dtype == torch.uint8 for mask in metric_obj.target_masks)
    assert results["test/image_auroc"] == pytest.approx(0.9)
    assert results["test/image_f1"] == pytest.approx(0.8)
    assert results["test/image_accuracy"] == pytest.approx(0.85)
    assert results["test/pixel_auroc"] == pytest.approx(0.7)
    assert results["test/pixel_f1"] == pytest.approx(0.6)
    assert results["test/iter_time"] >= 0.0
    assert progress_values == [100.0]


def test_test_native_resizes_predicted_mask_to_target_mask_shape(tmp_path: Path) -> None:
    small_map = torch.zeros((4, 4), dtype=torch.float32)
    small_map[:2, :2] = 1.0
    small_map[2:, 2:] = 0.0
    engine, datamodule, _ = _make_engine(tmp_path, scores=[0.8], anomaly_maps=[small_map])
    datamodule.test_dataloader.return_value = [
        SimpleNamespace(
            images=torch.zeros(1, 3, 8, 8),
            labels=torch.tensor([1]),
            masks=[torch.ones((1, 8, 8), dtype=torch.uint8)],
            imgs_info=None,
        )
    ]
    metric_obj = CollectAnomalyMetric()
    engine.test(metric=lambda _label_info: metric_obj)
    assert metric_obj.pred_masks is not None
    assert metric_obj.pred_masks[0].shape == (8, 8)
    assert int(metric_obj.pred_masks[0].sum().item()) == 16
    assert metric_obj.target is not None
    assert metric_obj.target.tolist() == [1]


def test_test_native_without_target_masks_passes_none(tmp_path: Path) -> None:
    engine, datamodule, _ = _make_engine(
        tmp_path,
        scores=[0.2, 0.8],
        anomaly_maps=[_make_map(0.0), _make_map(1.0)],
    )
    datamodule.test_dataloader.return_value = [
        SimpleNamespace(
            images=torch.zeros(2, 3, 8, 8),
            labels=torch.tensor([0, 1]),
            imgs_info=None,
        )
    ]
    metric_obj = CollectAnomalyMetric()
    engine.test(metric=lambda _label_info: metric_obj)
    assert metric_obj.target_masks is None
    assert metric_obj.pred_masks is not None


def test_test_native_uses_anomaly_detection_metric_fallback(tmp_path: Path) -> None:
    engine, datamodule, _ = _make_engine(
        tmp_path,
        scores=[0.1, 0.9],
        anomaly_maps=[torch.zeros((8, 8)), torch.ones((8, 8))],
    )
    datamodule.test_dataloader.return_value = [
        SimpleNamespace(
            images=torch.zeros(2, 3, 8, 8),
            labels=torch.tensor([0, 1]),
            masks=[
                torch.zeros((1, 8, 8), dtype=torch.uint8),
                torch.ones((1, 8, 8), dtype=torch.uint8),
            ],
            imgs_info=None,
        )
    ]
    results = engine.test()
    assert results["test/image_auroc"] == pytest.approx(1.0)
    assert results["test/image_f1"] == pytest.approx(1.0)
    assert results["test/image_accuracy"] == pytest.approx(1.0)
    assert results["test/pixel_auroc"] == pytest.approx(1.0)
    assert results["test/pixel_f1"] == pytest.approx(1.0)
    assert "test/iter_time" in results


def test_predict_native_from_datamodule_returns_scores_labels_masks(tmp_path: Path) -> None:
    maps = [_make_map(0.0), _make_map(1.0)]
    engine, datamodule, _ = _make_engine(tmp_path, scores=[0.2, 0.8], anomaly_maps=maps)
    datamodule.predict_dataloader.return_value = [SimpleNamespace(images=torch.zeros(2, 3, 8, 8), imgs_info=None)]

    predictions = engine.predict()

    assert len(predictions) == 2
    assert predictions[0].scores is not None
    assert predictions[0].scores.shape == (1,)
    assert float(predictions[0].scores.item()) == pytest.approx(0.2)
    assert predictions[0].label is not None
    assert predictions[0].label.tolist() == [0]
    assert predictions[0].masks is not None
    assert predictions[0].masks.shape == (8, 8)
    assert predictions[0].masks.dtype == torch.uint8
    assert int(predictions[0].masks.sum().item()) == 0
    assert predictions[0].img_info is not None
    assert predictions[0].img_info.ori_shape == (8, 8)

    assert predictions[1].label is not None
    assert predictions[1].label.tolist() == [1]
    assert predictions[1].scores is not None
    assert float(predictions[1].scores.item()) == pytest.approx(0.8)
    assert predictions[1].masks is not None
    assert predictions[1].masks.shape == (8, 8)
    assert int(predictions[1].masks.sum().item()) == 16


def test_predict_native_from_source_resizes_mask(tmp_path: Path) -> None:
    small_map = torch.zeros((4, 4), dtype=torch.float32)
    small_map[:2, :2] = 1.0
    engine, _, _ = _make_engine(tmp_path, scores=[0.75], anomaly_maps=[small_map])
    image_path = tmp_path / "sample.png"
    Image.fromarray(np.full((8, 6, 3), 128, dtype=np.uint8)).save(image_path)

    predictions = engine.predict(source=image_path)

    assert len(predictions) == 1
    assert predictions[0].label is not None
    assert predictions[0].label.tolist() == [1]
    assert predictions[0].scores is not None
    assert float(predictions[0].scores.item()) == pytest.approx(0.75)
    assert predictions[0].masks is not None
    assert predictions[0].masks.shape == (8, 6)
    assert int(predictions[0].masks.sum().item()) > 0
    assert predictions[0].img_info is not None
    assert predictions[0].img_info.ori_shape == (8, 6)


def _install_fake_anomalib(monkeypatch: pytest.MonkeyPatch, engine_cls: type, folder_cls: type) -> None:
    anomalib_module = ModuleType("anomalib")
    engine_module = ModuleType("anomalib.engine")
    engine_module.__dict__["Engine"] = engine_cls
    data_module = ModuleType("anomalib.data")
    data_module.__dict__["Folder"] = folder_cls
    anomalib_module.__dict__["engine"] = engine_module
    anomalib_module.__dict__["data"] = data_module
    monkeypatch.setitem(sys.modules, "anomalib", anomalib_module)
    monkeypatch.setitem(sys.modules, "anomalib.engine", engine_module)
    monkeypatch.setitem(sys.modules, "anomalib.data", data_module)


def test_train_native_passes_ground_truth_mask_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_checkpoint = tmp_path / "raw.ckpt"
    raw_checkpoint.write_bytes(b"ckpt")
    created: dict[str, Any] = {}

    class FakeEngine:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.best_model_path = str(raw_checkpoint)
            self._trainer = SimpleNamespace(
                callback_metrics={
                    "image_AUROC": torch.tensor(0.9),
                    "image_F1Score": torch.tensor(0.8),
                    "pixel_AUROC": torch.tensor(0.7),
                    "pixel_F1Score": torch.tensor(0.6),
                }
            )
            self.fit_calls: list[tuple[object, object]] = []
            created["engine"] = self

        @property
        def trainer(self) -> SimpleNamespace:
            return self._trainer

        def fit(self, model: object, datamodule: object = None) -> None:
            self.fit_calls.append((model, datamodule))

    class FakeFolder:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            created["folder"] = self

    _install_fake_anomalib(monkeypatch, FakeEngine, FakeFolder)

    datamodule = _fake_datamodule()
    model = AnomalibAnomalyDetectionModel("Padim", ["Normal", "Anomaly"], imgsz=64)
    fake_module = SimpleNamespace(lr=0.0, weight_decay=0.0)
    model._module = fake_module
    materialized = _materialized(tmp_path)
    engine = AnomalibEngine(
        model=model,
        data=datamodule,
        work_dir=tmp_path / "work",
        device="cpu",
        train_args={"epochs": 2, "batch": 4, "lr": 0.01, "weight_decay": 0.001},
    )
    monkeypatch.setattr(engine, "_prepare_materialized_dataset", lambda: materialized)

    metrics = engine.train(max_epochs=1, batch=2)

    folder = created["folder"]
    assert folder.kwargs["root"] == str(materialized.root)
    assert folder.kwargs["mask_dir"] == ["ground_truth/val/bad", "ground_truth/test/bad"]
    assert folder.kwargs["normal_dir"] == "train/good"
    assert folder.kwargs["abnormal_dir"] == ["val/bad", "test/bad"]
    assert created["engine"].fit_calls == [(fake_module, folder)]
    csv_path = tmp_path / "work" / "csv" / "version_0" / "metrics.csv"
    assert csv_path.exists()
    with csv_path.open(encoding="utf-8") as file_handle:
        rows = list(csv.DictReader(file_handle))
    assert len(rows) == 1
    assert float(rows[0]["val/image_AUROC"]) == pytest.approx(0.9)
    assert float(rows[0]["val/pixel_AUROC"]) == pytest.approx(0.7)
    assert metrics["val/image_AUROC"] == pytest.approx(0.9)
    assert metrics["val/pixel_F1Score"] == pytest.approx(0.6)


def test_prepare_materialized_dataset_uses_native_materializer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, datamodule, _ = _make_engine(tmp_path, scores=[0.5])
    materialized = _materialized(tmp_path)
    calls: list[object] = []

    def fake_materialize(data: object, work_dir: Path, *, reuse: bool = True) -> MaterializedDataset:
        calls.append((data, work_dir, reuse))
        return materialized

    monkeypatch.setattr("getitune.backend.anomalib.engine.materialize_anomaly_dataset", fake_materialize)
    result = engine._prepare_materialized_dataset()
    assert result is materialized
    assert calls == [(datamodule, tmp_path / "work", True)]
