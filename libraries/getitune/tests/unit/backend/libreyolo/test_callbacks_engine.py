# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import torch
from libreyolo.training.callbacks import TrainEndEvent, TrainEpochEvent, TrainStartEvent

from getitune.backend.libreyolo.callbacks import GetiMetricsCallback
from getitune.backend.libreyolo.engine import LibreYOLOEngine, _make_bboxes, _make_image_info


def test_metrics_callback_writes_geti_csv(tmp_path: Path) -> None:
    calls: list[float] = []
    cb = GetiMetricsCallback(work_dir=tmp_path, progress_fn=calls.append)
    cb.on_train_start(
        TrainStartEvent(
            start_epoch=0,
            total_epochs=2,
            model_family="libreyolo26",
            model_size="n",
            task="detect",
            save_dir=str(tmp_path),
        )
    )
    cb.on_train_epoch_end(
        TrainEpochEvent(
            epoch=0,
            total_epochs=2,
            model_family="libreyolo26",
            model_size="n",
            task="detect",
            save_dir=str(tmp_path),
            train_loss=1.5,
            train_loss_items={"box": 1.0, "cls": 0.5},
            lr={"pg0": 0.001},
            val_metrics={"metrics/mAP50-95": 0.25, "metrics/mAP50": 0.5},
            validated=True,
            is_best=True,
            current_metric=0.25,
            current_metric_name="metrics/mAP50-95",
            best_metric=0.25,
            best_metric_name="metrics/mAP50-95",
            best_epoch=1,
            epoch_seconds=1.0,
        )
    )
    cb.on_train_end(
        TrainEndEvent(
            total_epochs=2,
            completed_epochs=1,
            model_family="libreyolo26",
            model_size="n",
            task="detect",
            save_dir=str(tmp_path),
            final_loss=1.5,
            best_metric=0.25,
            best_epoch=1,
            total_seconds=2.0,
            results={"best_checkpoint": None, "last_checkpoint": None},
        )
    )
    csv_path = tmp_path / "csv" / "version_0" / "metrics.csv"
    assert csv_path.is_file()
    text = csv_path.read_text()
    assert "train/loss_bbox" in text
    assert "val/map" in text
    assert "lr" in text
    assert calls == [50.0]


def test_engine_helpers() -> None:
    device = torch.device("cpu")
    assert LibreYOLOEngine._precision_to_amp("32", device) is False
    assert LibreYOLOEngine._precision_to_amp("16-mixed", device) is False
    assert LibreYOLOEngine._format_torchmetrics_results({"map": 1, "map_per_class": [1, 2]}) == {"test/map": 1.0}
    assert LibreYOLOEngine._extract_progress_callback(None) == (None, 0.0, 100.0)
    assert LibreYOLOEngine.is_supported("model", "data") is False


def test_prediction_entity_helpers() -> None:
    info = _make_image_info(3, (640, 480))
    assert info.img_idx == 3
    assert info.ori_shape == (640, 480)
    bboxes = _make_bboxes(torch.tensor([[1.0, 2.0, 3.0, 4.0]]), (640, 480))
    assert bboxes.shape == (1, 4)
    assert bboxes.canvas_size == (640, 480)
