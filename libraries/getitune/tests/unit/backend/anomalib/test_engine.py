# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Anomalib engine (no anomalib package required)."""

from __future__ import annotations

import csv
import logging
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
from getitune.backend.anomalib.models.classification import AnomalibClassificationModel
from getitune.data.module import DataModule
from getitune.engine.utils.create import engine_class_for_backend
from getitune.types.export import ExportFormat
from getitune.types.label import LabelInfo
from getitune.types.precision import Precision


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
    )


def _fake_datamodule() -> DataModule:
    datamodule = MagicMock(spec=DataModule)
    datamodule.input_intensity_config = None
    datamodule.label_info = _label_info()
    datamodule.setup = MagicMock()
    return cast("DataModule", datamodule)


class FakeInnerModel:
    def __init__(self, scores: list[float]) -> None:
        self.scores = torch.tensor(scores, dtype=torch.float32)

    def __call__(self, images: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(pred_score=self.scores[: images.shape[0]], anomaly_map=None)


class FakeAnomalibModule:
    def __init__(self, scores: list[float]) -> None:
        self.model = FakeInnerModel(scores)
        self.pre_processor = None
        self.post_processor = SimpleNamespace(
            _image_threshold=torch.tensor(0.5),
            _pixel_threshold=torch.tensor(0.6),
            image_min=torch.tensor(0.0),
            image_max=torch.tensor(1.0),
            pixel_min=torch.tensor(0.0),
            pixel_max=torch.tensor(1.0),
        )

    def eval(self) -> FakeAnomalibModule:
        return self


def _install_fake_anomalib(
    monkeypatch: pytest.MonkeyPatch,
    engine_cls: type,
    folder_cls: type,
) -> None:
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


def test_engine_class_for_backend_returns_anomalib_engine() -> None:
    assert engine_class_for_backend("anomalib") is AnomalibEngine
    assert AnomalibEngine.backend_name == "anomalib"


def test_is_supported_checks_model_and_data_types() -> None:
    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    datamodule = _fake_datamodule()
    assert AnomalibEngine.is_supported(model, datamodule)
    assert AnomalibEngine.is_supported(model, "some/data")
    assert not AnomalibEngine.is_supported(object(), datamodule)
    assert not AnomalibEngine.is_supported(model, object())


def test_resolve_precision_handles_cpu_and_other_values(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert AnomalibEngine._resolve_precision("16-mixed", torch.device("cpu")) == "32-true"
    assert "not supported on CPU" in caplog.text
    assert AnomalibEngine._resolve_precision("16-mixed", torch.device("cuda")) == "16-mixed"
    assert AnomalibEngine._resolve_precision("bf16-mixed", torch.device("cuda")) == "bf16-mixed"
    assert AnomalibEngine._resolve_precision("32", torch.device("cpu")) == "32-true"
    assert AnomalibEngine._resolve_precision("32-true", torch.device("cpu")) == "32-true"
    assert AnomalibEngine._resolve_precision(None, torch.device("cuda")) == "32-true"
    assert AnomalibEngine._resolve_precision("nonsense", torch.device("cuda")) == "32-true"


def test_prepare_module_for_inference_moves_to_device_and_sets_eval(tmp_path: Path) -> None:
    calls: list[tuple[str, object]] = []

    class FakeModule:
        def to(self, device: torch.device) -> FakeModule:
            calls.append(("to", device))
            return self

        def eval(self) -> FakeModule:
            calls.append(("eval", None))
            return self

    fake_module = FakeModule()
    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    model._module = fake_module
    engine = AnomalibEngine(model=model, data=_fake_datamodule(), work_dir=tmp_path, device="xpu")

    result = engine._prepare_module_for_inference()

    assert result is fake_module
    assert calls == [("to", torch.device("xpu")), ("eval", None)]


def test_create_anomalib_engine_uses_xpu_strategy_and_precision_plugin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: dict[str, Any] = {}

    class FakeEngine:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            created["engine"] = self

    class FakeFolder:
        pass

    _install_fake_anomalib(monkeypatch, FakeEngine, FakeFolder)
    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    engine = AnomalibEngine(model=model, data=_fake_datamodule(), work_dir=tmp_path, device="xpu")

    engine._create_anomalib_engine(epochs=2, precision="16-mixed", callbacks=[], trainer_kwargs={})

    kwargs = created["engine"].kwargs
    assert kwargs["accelerator"] == "xpu"
    assert kwargs["strategy"] == "xpu_single"
    assert kwargs["precision"] is None
    plugin = kwargs["plugins"][0]
    assert plugin.device == "xpu"
    assert plugin.precision == "bf16-mixed"


def test_resolve_batch_size_clamps_efficient_ad(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    efficient_ad = AnomalibEngine(
        model=AnomalibClassificationModel("EfficientAd", ["Normal", "Anomaly"]),
        data=_fake_datamodule(),
        work_dir=tmp_path / "work",
        device="cpu",
        train_args={"batch": 32},
    )
    padim = AnomalibEngine(
        model=AnomalibClassificationModel("Padim", ["Normal", "Anomaly"]),
        data=_fake_datamodule(),
        work_dir=tmp_path / "work",
        device="cpu",
        train_args={"batch": 32},
    )

    with caplog.at_level(logging.WARNING):
        assert efficient_ad._resolve_batch_size(None) == 1
        assert efficient_ad._resolve_batch_size(8) == 1
    assert "EfficientAd requires a training batch size of 1" in caplog.text
    assert padim._resolve_batch_size(8) == 8


def test_train_delegates_and_writes_checkpoint_and_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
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
                    "non_scalar": torch.tensor([1.0, 2.0]),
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
    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"], imgsz=64)
    fake_module = SimpleNamespace(lr=0.0, weight_decay=0.0)
    model._module = fake_module
    materialized = _materialized(tmp_path)

    engine = AnomalibEngine(
        model=model,
        data=datamodule,
        work_dir=tmp_path / "work",
        device="cpu",
        train_args={"epochs": 2, "batch": 4, "lr": 0.01, "weight_decay": 0.001},
        export_args={"confidence_threshold": 0.5},
    )
    monkeypatch.setattr(engine, "_prepare_materialized_dataset", lambda: materialized)

    progress_values: list[float] = []
    progress_callback = SimpleNamespace(
        _on_progress_update=lambda value: progress_values.append(value),
        _min_p=0.0,
        _max_p=100.0,
    )
    with caplog.at_level(logging.WARNING):
        metrics = engine.train(
            max_epochs=3,
            batch=8,
            precision="16-mixed",
            callbacks=[progress_callback],
            devices=[0, 1],
            unknown_foo=1,
        )

    fake_engine = created["engine"]
    assert fake_engine.kwargs["max_epochs"] == 3
    assert fake_engine.kwargs["accelerator"] == "cpu"
    assert fake_engine.kwargs["devices"] == 1
    assert fake_engine.kwargs["precision"] == "32-true"
    assert fake_engine.kwargs["logger"] is False
    assert fake_engine.kwargs["enable_progress_bar"] is False
    assert fake_engine.kwargs["enable_model_summary"] is False
    assert fake_engine.kwargs["default_root_dir"] == tmp_path / "work" / "anomalib"
    assert progress_callback in fake_engine.kwargs["callbacks"]
    assert any(type(cb).__name__ == "MetricsRecorder" for cb in fake_engine.kwargs["callbacks"])

    folder = created["folder"]
    assert folder.kwargs["root"] == str(materialized.root)
    assert folder.kwargs["normal_dir"] == "train/good"
    assert folder.kwargs["normal_test_dir"] == ["val/good", "test/good"]
    assert folder.kwargs["abnormal_dir"] == ["val/bad", "test/bad"]
    assert folder.kwargs["train_batch_size"] == 8
    assert folder.kwargs["eval_batch_size"] == 8
    assert folder.kwargs["num_workers"] == 0
    assert folder.kwargs["val_split_mode"] == "same_as_test"
    assert folder.kwargs["test_split_mode"] == "from_dir"

    assert fake_engine.fit_calls == [(fake_module, folder)]
    assert fake_module.lr == pytest.approx(0.01)
    assert fake_module.weight_decay == pytest.approx(0.001)

    canonical = tmp_path / "work" / "best_checkpoint.pt"
    assert canonical.exists()
    assert engine.best_checkpoint == canonical
    pointer = tmp_path / "work" / ".last_train_checkpoint"
    assert pointer.read_text(encoding="utf-8").strip() == str(canonical)

    csv_path = tmp_path / "work" / "csv" / "version_0" / "metrics.csv"
    assert csv_path.exists()
    with csv_path.open(encoding="utf-8") as file_handle:
        rows = list(csv.DictReader(file_handle))
    assert len(rows) == 1
    assert float(rows[0]["val/image_AUROC"]) == pytest.approx(0.9)
    assert float(rows[0]["val/image_F1Score"]) == pytest.approx(0.8)

    assert metrics["val/image_AUROC"] == pytest.approx(0.9)
    assert metrics["val/image_F1Score"] == pytest.approx(0.8)
    assert "multi-device" in caplog.text
    assert "Ignoring unsupported training argument 'unknown_foo'" in caplog.text


def _make_eval_engine(
    tmp_path: Path,
    scores: list[float],
    label_names: list[str],
    target_labels: list[int],
) -> tuple[AnomalibEngine, Any, AnomalibClassificationModel]:
    datamodule = _fake_datamodule()
    datamodule.label_info = _label_info(label_names)
    datamodule.test_dataloader.return_value = [
        SimpleNamespace(
            images=torch.zeros(len(scores), 3, 8, 8),
            labels=[torch.tensor(label) for label in target_labels],
            imgs_info=None,
        )
    ]
    model = AnomalibClassificationModel("Padim", label_names)
    model._module = FakeAnomalibModule(scores)
    engine = AnomalibEngine(model=model, data=datamodule, work_dir=tmp_path / "work", device="cpu")
    return engine, datamodule, model


def test_test_with_metric_callable_maps_scores_to_probabilities(tmp_path: Path) -> None:
    engine, datamodule, model = _make_eval_engine(tmp_path, [0.25, 0.75], ["Normal", "Anomaly"], [0, 1])

    class CollectMetric:
        def __init__(self) -> None:
            self.preds: torch.Tensor | None = None
            self.target: torch.Tensor | None = None

        def to(self, device: torch.device) -> CollectMetric:
            del device
            return self

        def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
            self.preds = preds.detach().clone()
            self.target = target.detach().clone()

        def compute(self) -> dict[str, torch.Tensor]:
            assert self.preds is not None
            assert self.target is not None
            accuracy = torch.eq(self.preds.argmax(dim=1), self.target).float().mean()
            return {"accuracy": accuracy, "f1-score": torch.tensor(0.9)}

    metric_obj = CollectMetric()
    metric_calls: list[LabelInfo] = []

    def metric_callable(label_info: LabelInfo) -> CollectMetric:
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
    assert metric_obj.target is not None
    expected_probs = torch.tensor([[0.75, 0.25], [0.25, 0.75]])
    assert torch.allclose(metric_obj.preds, expected_probs, atol=1e-6)
    assert metric_obj.target.tolist() == [0, 1]
    assert results["test/accuracy"] == pytest.approx(1.0)
    assert results["test/f1-score"] == pytest.approx(0.9)
    assert results["test/iter_time"] >= 0.0
    assert progress_values == [100.0]


def test_test_respects_reversed_label_order(tmp_path: Path) -> None:
    engine, _, _ = _make_eval_engine(tmp_path, [0.25, 0.75], ["Anomaly", "Normal"], [1, 0])

    class CollectMetric:
        def __init__(self) -> None:
            self.preds: torch.Tensor | None = None

        def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
            del target
            self.preds = preds.detach().clone()

        def compute(self) -> dict[str, torch.Tensor]:
            return {"accuracy": torch.tensor(1.0)}

    metric_obj = CollectMetric()
    results = engine.test(metric=lambda _label_info: metric_obj)
    assert results["test/accuracy"] == pytest.approx(1.0)
    assert torch.allclose(metric_obj.preds, torch.tensor([[0.25, 0.75], [0.75, 0.25]]), atol=1e-6)


def test_test_without_metric_computes_basic_accuracy_and_f1(tmp_path: Path) -> None:
    engine, _, _ = _make_eval_engine(tmp_path, [0.25, 0.75], ["Normal", "Anomaly"], [0, 1])
    results = engine.test()
    assert results["test/accuracy"] == pytest.approx(1.0)
    assert results["test/f1-score"] == pytest.approx(1.0)
    assert "test/iter_time" in results


def test_test_loads_provided_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _ = _make_eval_engine(tmp_path, [0.25, 0.75], ["Normal", "Anomaly"], [0, 1])
    loaded: list[Path] = []
    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"ckpt")
    monkeypatch.setattr(engine.model, "load_checkpoint", lambda path: loaded.append(Path(path)))
    engine.test(checkpoint=checkpoint)
    assert loaded == [checkpoint]


def test_predict_from_datamodule_returns_predictions(tmp_path: Path) -> None:
    engine, datamodule, _ = _make_eval_engine(tmp_path, [0.25, 0.75], ["Normal", "Anomaly"], [0, 1])
    datamodule.predict_dataloader.return_value = [SimpleNamespace(images=torch.zeros(2, 3, 8, 8), imgs_info=None)]
    predictions = engine.predict()
    assert len(predictions) == 2
    assert predictions[0].scores is not None
    assert predictions[0].scores.shape == (2,)
    assert torch.allclose(predictions[0].scores, torch.tensor([0.75, 0.25]), atol=1e-6)
    assert predictions[0].label is not None
    assert predictions[0].label.item() == 0
    assert predictions[1].label is not None
    assert predictions[1].label.item() == 1
    assert predictions[0].img_info is not None
    assert predictions[0].img_info.ori_shape == (8, 8)


def test_predict_from_source_path(tmp_path: Path) -> None:
    engine, _, _ = _make_eval_engine(tmp_path, [0.75], ["Normal", "Anomaly"], [1])
    image_path = tmp_path / "sample.png"
    Image.fromarray(np.full((8, 6, 3), 128, dtype=np.uint8)).save(image_path)
    predictions = engine.predict(source=image_path)
    assert len(predictions) == 1
    assert predictions[0].scores is not None
    assert torch.allclose(predictions[0].scores, torch.tensor([0.25, 0.75]), atol=1e-6)
    assert predictions[0].label is not None
    assert predictions[0].label.item() == 1
    assert predictions[0].img_info is not None
    assert predictions[0].img_info.ori_shape == (8, 6)


def test_export_loads_checkpoint_and_delegates_to_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datamodule = _fake_datamodule()
    model = AnomalibClassificationModel("Padim", ["Normal", "Anomaly"])
    model._module = SimpleNamespace()
    engine = AnomalibEngine(
        model=model,
        data=datamodule,
        work_dir=tmp_path / "work",
        device="cpu",
        export_args={"confidence_threshold": 0.7},
    )
    loaded: list[Path] = []
    export_calls: list[dict[str, object]] = []
    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"ckpt")
    expected_export = tmp_path / "work" / "exported_model.onnx"

    def fake_load(path: Path) -> None:
        loaded.append(Path(path))

    def fake_export(**kwargs: object) -> Path:
        export_calls.append(kwargs)
        return expected_export

    monkeypatch.setattr(engine.model, "load_checkpoint", fake_load)
    monkeypatch.setattr(engine.model, "export", fake_export)

    result = engine.export(
        checkpoint=checkpoint,
        export_format=ExportFormat.ONNX,
        export_precision=Precision.FP16,
    )
    assert result == expected_export
    assert loaded == [checkpoint]
    assert export_calls == [
        {
            "output_dir": tmp_path / "work",
            "base_name": "exported_model",
            "export_format": ExportFormat.ONNX,
            "precision": Precision.FP16,
            "export_args": {"confidence_threshold": 0.7},
        }
    ]
