# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bridge LibreYOLO training callbacks to getitune metrics and progress."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from libreyolo.training.callbacks import TrainEndEvent, TrainEpochEvent, TrainStartEvent

logger = logging.getLogger(__name__)

_DEFAULT_METRIC_KEYS: dict[str, str] = {
    "metrics/mAP50-95": "val/map",
    "metrics/mAP50": "val/map_50",
    "metrics/mAP50-95(B)": "val/map",
    "metrics/mAP50(B)": "val/map_50",
    "metrics/mAP50-95(M)": "val/map",
    "metrics/mAP50(M)": "val/map_50",
    "metrics/precision": "val/precision",
    "metrics/recall": "val/recall",
    "metrics/precision(B)": "val/precision",
    "metrics/recall(B)": "val/recall",
    "box": "train/loss_bbox",
    "ce": "train/loss_ce",
    "cls": "train/loss_cls",
    "l1": "train/loss_l1",
    "metrics/accuracy_top1": "val/accuracy",
    "metrics/accuracy_top5": "val/accuracy_top5",
    "train/loss": "train/total_loss",
    "lr/pg0": "lr",
    "lr/lr0": "lr",
}


class GetiMetricsCallback:
    """LibreYOLO callback that writes getitune-style metrics and progress."""

    def __init__(
        self,
        *,
        work_dir: Path,
        progress_fn: Callable[[float], None] | None = None,
        progress_min: float = 0.0,
        progress_max: float = 100.0,
        metric_keys: dict[str, str] | None = None,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.progress_fn = progress_fn
        self.progress_min = progress_min
        self.progress_max = progress_max
        self.metric_keys = {**_DEFAULT_METRIC_KEYS, **(metric_keys or {})}
        self._rows: list[dict[str, object]] = []
        self._columns: list[str] = ["epoch", "step"]

    def _mapped(self, metrics: dict[str, object], *, prefix: str = "") -> dict[str, float]:
        mapped: dict[str, float] = {}
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            mapped_key = self.metric_keys.get(key, key)
            if prefix and not mapped_key.startswith(prefix):
                mapped_key = f"{prefix}{mapped_key}"
            mapped[mapped_key] = float(value)
        return mapped

    def on_train_start(self, event: TrainStartEvent) -> None:
        """Reset metric state at the start of training."""
        self._rows = []
        self._columns = ["epoch", "step"]

    def on_train_epoch_end(self, event: TrainEpochEvent) -> None:
        """Record one epoch of metrics and report progress."""
        row: dict[str, object] = {"epoch": int(event.epoch), "step": int(event.epoch)}
        row.update(self._mapped(dict(event.train_loss_items), prefix="train/"))
        row.update(self._mapped(dict(event.val_metrics)))
        row.update(self._mapped({"lr/pg0": next(iter(event.lr.values()), None)} if event.lr else {}))
        if event.train_loss is not None:
            row.setdefault("train/total_loss", float(event.train_loss))
        self._rows.append(row)
        for key in row:
            if key not in self._columns:
                self._columns.append(key)
        self._write_csv()
        if self.progress_fn is not None:
            total = max(1, int(event.total_epochs))
            fraction = min((int(event.epoch) + 1) / total, 1.0)
            self.progress_fn(self.progress_min + fraction * (self.progress_max - self.progress_min))
        logger.info(
            "Epoch %s/%s: %s",
            int(event.epoch) + 1,
            int(event.total_epochs),
            ", ".join(f"{k}={v:.4f}" for k, v in row.items() if isinstance(v, float)),
        )

    def on_train_end(self, event: TrainEndEvent) -> None:
        """Flush metrics at the end of training."""
        self._write_csv()

    def on_train_exception(self, event: object) -> None:
        """Ignore training exceptions; the trainer propagates them."""
        del event

    def _write_csv(self) -> None:
        csv_dir = self.work_dir / "csv" / "version_0"
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / "metrics.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._columns, extrasaction="ignore")
            writer.writeheader()
            for row in self._rows:
                writer.writerow({key: row.get(key, "") for key in self._columns})
