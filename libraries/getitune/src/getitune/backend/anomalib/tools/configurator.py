# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Configurator for Anomalib recipes."""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any
from warnings import warn

from jsonargparse import ArgumentParser, Namespace

from getitune.backend.anomalib.models.anomaly import AnomalibAnomalyDetectionModel
from getitune.backend.anomalib.models.base import AnomalibModel
from getitune.backend.anomalib.models.classification import AnomalibClassificationModel
from getitune.backend.anomalib.tools.utils import (
    RECIPE_DIR,
    SUPPORTED_TASKS,
    TASK_TO_RECIPE_SUBDIR,
    build_subset_config,
    flatten_overrides,
    load_recipe,
)
from getitune.config.data import TileConfig
from getitune.data.module import DataModule
from getitune.types.device import DeviceType
from getitune.types.label import LabelInfo
from getitune.types.task import TaskType

if TYPE_CHECKING:
    from collections.abc import Mapping

    from getitune.backend.anomalib.engine import AnomalibEngine
    from getitune.types import PathLike

logger = logging.getLogger(__name__)

_TRAINING_KEYS = frozenset(
    {
        "learning_rate",
        "weight_decay",
        "max_epochs",
        "batch_size",
        "num_workers",
        "input_size_height",
        "input_size_width",
        "early_stopping",
        "scheduler",
        "gradient_clip",
        "gradient_accumulation",
    }
)


class Configurator:
    """Load Anomalib recipes and instantiate backend objects.

    Args:
        data: One of:
            - ``Path`` / ``str``: Geti dataset root path.
            - ``DataModule``: A fully built DataModule instance.
        model: One of:
            - ``str``: Model recipe name (e.g. ``"anomalib_padim"``) resolved
              against the recipes folder using the configured task.
            - ``Path``: Path to a model recipe YAML file. Loaded directly.
            - ``AnomalibModel``: An already-instantiated model.
        task: Task identifier (``MULTI_CLASS_CLS`` or ``ANOMALY_DETECTION``).
        training: Optional training args dict merged over the recipe.
        export: Optional export config dict merged over the recipe.
    """

    def __init__(
        self,
        data: PathLike | DataModule,
        model: str | PathLike | AnomalibModel,
        *,
        task: str | TaskType | None = None,
        training: dict[str, Any] | None = None,
        export: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(data, (str, os.PathLike)):
            self._data_root: Path | None = Path(data).resolve()
            self._datamodule: DataModule | None = None
        elif isinstance(data, DataModule):
            self._data_root = None
            self._datamodule = data
        else:
            msg = f"data must be PathLike or DataModule, got {type(data).__name__}"
            raise TypeError(msg)

        if task is not None:
            task_value = task.value if isinstance(task, TaskType) else str(task)
            if task_value not in SUPPORTED_TASKS:
                msg = f"Unsupported task '{task_value}'. Supported: {sorted(SUPPORTED_TASKS)}"
                raise ValueError(msg)
            self._task: str | None = task_value
        else:
            self._task = None

        self._model_config: dict[str, Any] | None = None
        self._model: AnomalibModel | None = None
        self._data_config: dict[str, Any] | None = None
        self._training: dict[str, Any] = {}
        self._export: dict[str, Any] = {}

        if isinstance(model, AnomalibModel):
            self._model = model
        elif isinstance(model, (str, os.PathLike)):
            model_path = self._resolve_model_path(model)
            recipe = load_recipe(model_path)
            self._model_config = self._extract_model_section(recipe, model_path)
            self._data_config = recipe.get("data")
            self._training = copy.deepcopy(recipe.get("training", {}))
            self._export = copy.deepcopy(recipe.get("export", {}))
            if self._task is None and isinstance(recipe.get("task"), str):
                self._task = recipe["task"]
        else:
            msg = f"model must be str, PathLike, or AnomalibModel, got {type(model).__name__}"
            raise TypeError(msg)

        if training:
            self._training.update(copy.deepcopy(training))
        if export:
            self._export.update(copy.deepcopy(export))

    def _resolve_model_path(self, model_ref: str | PathLike) -> Path:
        """Resolve a model recipe name or path to an absolute file path."""
        model_str = str(model_ref)

        if isinstance(model_ref, Path) or os.sep in model_str:
            path = Path(model_ref).resolve()
            if not path.exists():
                msg = f"Recipe not found: {path}"
                raise FileNotFoundError(msg)
            return path

        if self._task is None:
            msg = f"Cannot resolve model name '{model_str}' without task=. Provide task= or pass a full path."
            raise ValueError(msg)

        subdir = TASK_TO_RECIPE_SUBDIR.get(self._task)
        if subdir is None:
            msg = f"No recipe subdir for task '{self._task}'"
            raise ValueError(msg)

        path = (RECIPE_DIR / subdir / f"{model_str}.yaml").resolve()
        if not path.exists():
            msg = (
                f"Recipe not found: {path}\n"
                f"Model name should match recipe filename (e.g., 'anomalib_padim' for 'anomalib_padim.yaml')"
            )
            raise FileNotFoundError(msg)
        return path

    @staticmethod
    def _extract_model_section(recipe: dict[str, Any], recipe_path: Path) -> dict[str, Any]:
        """Extract and validate the model section from a loaded recipe."""
        model_config = recipe.get("model")
        if not isinstance(model_config, dict):
            msg = f"Recipe at {recipe_path} is missing a valid 'model' section"
            raise TypeError(msg)
        if "class_path" not in model_config:
            msg = f"Recipe at {recipe_path} has a 'model' section without 'class_path'"
            raise ValueError(msg)
        return copy.deepcopy(model_config)

    @property
    def task(self) -> str | None:
        """Configured task identifier."""
        return self._task

    @property
    def datamodule(self) -> DataModule | None:
        """The DataModule if provided or built, otherwise ``None``."""
        return self._datamodule

    @property
    def data_root(self) -> Path | None:
        """Data root path if provided, otherwise ``None``."""
        return self._data_root

    @property
    def model(self) -> AnomalibModel | None:
        """The AnomalibModel if already built, otherwise ``None``."""
        if self._model is None:
            msg = "Model not instantiated yet. Call create_model() with label_info to build it."
            warn(msg, stacklevel=2)
        return self._model

    @property
    def model_config(self) -> dict[str, Any] | None:
        """Stored model section from the recipe."""
        return self._model_config

    @property
    def training(self) -> dict[str, Any]:
        """Training configuration dict (epochs, batch, lr, weight_decay, etc.)."""
        return self._training

    @property
    def export(self) -> dict[str, Any]:
        """Export configuration dict (format, precision, thresholds)."""
        return self._export

    @classmethod
    def _from_recipe_dict(cls, recipe: dict[str, Any], recipe_path: Path) -> Configurator:
        """Internal factory: create a Configurator from an already-loaded recipe dict."""
        instance = cls.__new__(cls)
        v = vars(instance)

        v["_data_root"] = None
        v["_datamodule"] = None
        v["_model"] = None

        task = recipe.get("task")
        if task not in SUPPORTED_TASKS:
            msg = f"Unsupported task '{task}'. Supported: {sorted(SUPPORTED_TASKS)}"
            raise ValueError(msg)
        v["_task"] = task

        v["_model_config"] = cls._extract_model_section(recipe, recipe_path)
        v["_data_config"] = recipe.get("data")
        v["_training"] = copy.deepcopy(recipe.get("training", {}))
        v["_export"] = copy.deepcopy(recipe.get("export", {}))

        return instance

    @classmethod
    def convert(cls, recipe_path: PathLike, hyper_parameters: dict[str, Any] | None = None) -> dict[str, Any]:
        """Load an Anomalib recipe, apply hyper-parameters, and return a config dict.

        Args:
            recipe_path: Path to the recipe YAML file.
            hyper_parameters: Optional Geti-style hyper-parameters (training
                dict, or the training keys at the top level).

        Returns:
            Flat config dict with ``backend``, ``task``, ``model``, ``data``,
            ``training``, ``export``, and ``max_epochs`` keys.
        """
        path = Path(recipe_path)
        if not path.exists():
            msg = f"Recipe file not found: {path}"
            raise FileNotFoundError(msg)

        recipe = load_recipe(path)
        if recipe.get("backend") != "anomalib":
            msg = f"Expected backend 'anomalib', got '{recipe.get('backend')}'"
            raise ValueError(msg)

        configurator = cls._from_recipe_dict(recipe, path)
        if hyper_parameters:
            configurator.apply_hyper_parameters(hyper_parameters)

        return configurator.to_config_dict()

    @staticmethod
    def _extract_training_hyper_parameters(hyper_parameters: dict[str, Any]) -> dict[str, Any]:
        training = hyper_parameters.get("training")
        if isinstance(training, dict):
            return training
        if any(key in hyper_parameters for key in _TRAINING_KEYS):
            return hyper_parameters
        return {}

    def apply_hyper_parameters(self, hyper_parameters: dict[str, Any]) -> None:
        """Apply standard Geti hyper-parameters to the Anomalib config.

        Maps ``learning_rate`` -> ``lr``, ``weight_decay`` -> ``weight_decay``,
        ``max_epochs`` -> ``epochs``, ``batch_size`` -> ``batch`` and data
        subset batch sizes, ``num_workers`` -> data subsets,
        ``input_size_height``/``input_size_width`` -> model ``imgsz`` (square
        max) and data ``input_size``, and ``early_stopping`` -> ``patience``.
        Gradient clipping and accumulation map onto Lightning trainer args;
        scheduler settings are ignored with a warning because Anomalib models
        own their optimization setup.
        """
        training = self._extract_training_hyper_parameters(hyper_parameters)
        if not training:
            return

        if (lr := training.get("learning_rate")) is not None:
            self._training["lr"] = float(lr)
        if (weight_decay := training.get("weight_decay")) is not None:
            self._training["weight_decay"] = float(weight_decay)
        if (max_epochs := training.get("max_epochs")) is not None:
            self._training["epochs"] = int(max_epochs)
        if (batch_size := training.get("batch_size")) is not None:
            batch = int(batch_size)
            self._training["batch"] = batch
            if self._data_config is not None:
                for subset in ("train_subset", "val_subset", "test_subset"):
                    if subset in self._data_config and isinstance(self._data_config[subset], dict):
                        self._data_config[subset]["batch_size"] = batch
        if (num_workers := training.get("num_workers")) is not None and self._data_config is not None:
            workers = int(num_workers)
            for subset in ("train_subset", "val_subset", "test_subset"):
                if subset in self._data_config and isinstance(self._data_config[subset], dict):
                    self._data_config[subset]["num_workers"] = workers

        height = training.get("input_size_height")
        width = training.get("input_size_width")
        if height is not None and width is not None:
            h, w = int(height), int(width)
            if self._model_config is not None:
                self._model_config.setdefault("init_args", {})["imgsz"] = max(h, w)
            if self._data_config is not None:
                self._data_config["input_size"] = [h, w]

        early_stopping = training.get("early_stopping")
        if isinstance(early_stopping, dict):
            if early_stopping.get("enable") is False:
                self._training["patience"] = 0
            elif early_stopping.get("enable") is True and early_stopping.get("patience") is not None:
                self._training["patience"] = int(early_stopping["patience"])

        self._apply_scheduler(training.get("scheduler"))
        self._apply_gradient_clip(training.get("gradient_clip"))
        self._apply_gradient_accumulation(training.get("gradient_accumulation"))

    def _apply_scheduler(self, scheduler_cfg: dict[str, Any] | None) -> None:
        if isinstance(scheduler_cfg, dict) and scheduler_cfg:
            logger.warning(
                "Scheduler settings %s are not supported by the anomalib backend and will be ignored.",
                scheduler_cfg,
            )

    def _apply_gradient_clip(self, gradient_clip_cfg: dict[str, Any] | None) -> None:
        if not isinstance(gradient_clip_cfg, dict):
            return
        if gradient_clip_cfg.get("enable"):
            max_norm = gradient_clip_cfg.get("max_grad_norm")
            if max_norm is not None:
                self._training["gradient_clip_val"] = float(max_norm)
        else:
            self._training["gradient_clip_val"] = None

    def _apply_gradient_accumulation(self, gradient_accum_cfg: dict[str, Any] | None) -> None:
        if not isinstance(gradient_accum_cfg, dict):
            return
        if gradient_accum_cfg.get("enable"):
            batches = gradient_accum_cfg.get("batches", 1)
            if batches is not None and int(batches) > 1:
                self._training["accumulate_grad_batches"] = int(batches)
            else:
                self._training["accumulate_grad_batches"] = 1
        else:
            self._training["accumulate_grad_batches"] = 1

    def to_config_dict(self) -> dict[str, Any]:
        """Return the config consumed by the application trainer."""
        config: dict[str, Any] = {
            "backend": "anomalib",
            "task": self._task,
        }

        if self._model_config is not None:
            config["model"] = copy.deepcopy(self._model_config)
        elif self._model is not None:
            config["model"] = {
                "class_path": f"{type(self._model).__module__}.{type(self._model).__qualname__}",
                "init_args": {
                    "model_name": self._model.model_name,
                    "pretrained": self._model.pretrained,
                    "imgsz": self._model.imgsz,
                },
            }

        if self._data_config is not None:
            data = copy.deepcopy(self._data_config)
            data.setdefault("tile_config", {"enable_tiler": False, "enable_adaptive_tiling": False})
            config["data"] = data
        elif self._datamodule is not None:
            config["data"] = self._reconstruct_data_config(self._datamodule)

        if self._training:
            config["training"] = copy.deepcopy(self._training)
            if "epochs" in self._training:
                config["max_epochs"] = self._training["epochs"]

        if self._export:
            config["export"] = copy.deepcopy(self._export)

        return config

    def apply_overrides(self, overrides: Mapping[str, Any] | None = None) -> None:
        """Merge supported dot-path overrides into the config."""
        if not overrides:
            return
        for key, value in flatten_overrides(overrides).items():
            self._set_dot_path(key, value)

    def _set_dot_path(self, key: str, value: object) -> None:
        parts = key.split(".")
        if len(parts) < 2:
            msg = f"Override key must be a dot path, got '{key}'"
            raise ValueError(msg)

        section = parts[0]
        rest = parts[1:]

        if section == "training":
            self._set_nested(self._training, rest, value)
        elif section == "export":
            self._set_nested(self._export, rest, value)
        elif section == "model" and self._model_config is not None:
            self._set_nested(self._model_config, rest, value)
        elif section == "data" and self._data_config is not None:
            self._set_nested(self._data_config, rest, value)
        else:
            msg = f"Cannot set override '{key}': section '{section}' is not available in this configurator"
            raise KeyError(msg)

    @staticmethod
    def _set_nested(d: dict[str, Any], parts: list[str], value: object) -> None:
        current = d
        for part in parts[:-1]:
            next_value = current.setdefault(part, {})
            if not isinstance(next_value, dict):
                msg = f"Cannot set '{'.'.join(parts)}': '{part}' is not a mapping"
                raise TypeError(msg)
            current = next_value
        current[parts[-1]] = value

    def build_datamodule(self, data_root: PathLike | None = None) -> DataModule:
        """Build a Geti DataModule from the stored data config."""
        if self._datamodule is not None:
            return self._datamodule
        if self._data_config is None:
            msg = "No data config available. The model must resolve to a recipe file."
            raise ValueError(msg)
        if self._task is None:
            msg = "task is required to build DataModule"
            raise ValueError(msg)

        root = data_root if data_root is not None else self._data_root
        if root is None:
            msg = "data_root is required. Pass it to build_datamodule() or to the constructor as data=."
            raise ValueError(msg)

        data_config = self._data_config
        if "input_size" not in data_config:
            msg = "data config is missing 'input_size'"
            raise ValueError(msg)
        input_size_raw = data_config["input_size"]
        if not isinstance(input_size_raw, (list, tuple)):
            msg = f"input_size must be list or tuple, got {type(input_size_raw)}"
            raise TypeError(msg)
        if len(input_size_raw) != 2:
            msg = f"input_size must have 2 elements, got {len(input_size_raw)}"
            raise ValueError(msg)
        input_size = (int(input_size_raw[0]), int(input_size_raw[1]))

        for subset_name in ("train", "val", "test"):
            key = f"{subset_name}_subset"
            if key not in data_config:
                msg = f"data config is missing '{key}'"
                raise ValueError(msg)

        train_subset = build_subset_config(data_config, "train", input_size)
        val_subset = build_subset_config(data_config, "val", input_size)
        test_subset = build_subset_config(data_config, "test", input_size)

        self._datamodule = DataModule(
            task=TaskType(self._task),
            data_root=str(root),
            train_subset=train_subset,
            val_subset=val_subset,
            test_subset=test_subset,
            tile_config=TileConfig(enable_tiler=False),
            input_size=input_size,
        )
        return self._datamodule

    def create_model(self, label_info: LabelInfo | int, weights_path: PathLike | None = None) -> AnomalibModel:
        """Instantiate the configured Anomalib model via jsonargparse."""
        if self._model is not None:
            if weights_path is not None:
                self._model.load_checkpoint(weights_path)
            return self._model

        model_config = copy.deepcopy(self._model_config)
        if model_config is None:
            msg = "Model config is not loaded. Ensure the recipe has a 'model' section."
            raise ValueError(msg)
        if isinstance(label_info, int):
            label_info = LabelInfo.from_num_classes(num_classes=label_info)
        model_config.setdefault("init_args", {})["label_info"] = label_info.as_dict()

        model_parser = ArgumentParser()
        model_parser.add_subclass_arguments(AnomalibModel, "model", required=False, fail_untyped=False)
        model = model_parser.instantiate_classes(Namespace(model=model_config)).get("model")
        if not isinstance(model, AnomalibModel):
            msg = f"Instantiated model is not an AnomalibModel: {type(model).__name__}"
            raise TypeError(msg)

        if weights_path is not None:
            model.load_checkpoint(weights_path)

        self._model = model
        return model

    def create_engine(
        self,
        model: AnomalibModel,
        data: DataModule | PathLike | None = None,
        work_dir: PathLike | None = None,
        device: str | DeviceType = DeviceType.auto,
        **engine_kwargs,
    ) -> AnomalibEngine:
        """Instantiate the configured Anomalib engine."""
        from getitune.backend.anomalib.engine import AnomalibEngine as _AnomalibEngine

        if data is None:
            if self._datamodule is not None:
                data = self._datamodule
            elif self._data_root is not None:
                data = self._data_root
            else:
                msg = "No data available. Pass data= to create_engine() or call build_datamodule() first."
                raise ValueError(msg)

        return _AnomalibEngine(
            model=model,
            data=data,
            work_dir=work_dir,
            device=device,
            train_args=copy.deepcopy(self._training),
            export_args=copy.deepcopy(self._export),
            **engine_kwargs,
        )

    @staticmethod
    def _reconstruct_data_config(datamodule: DataModule) -> dict[str, Any]:
        """Build a data config dict from a live DataModule for to_config_dict()."""
        config: dict[str, Any] = {
            "input_size": list(datamodule.input_size) if datamodule.input_size else None,
            "tile_config": {
                "enable_tiler": datamodule.tile_config.enable_tiler,
                "enable_adaptive_tiling": datamodule.tile_config.enable_adaptive_tiling,
            },
        }
        for name, subset_cfg in [
            ("train", datamodule.train_subset),
            ("val", datamodule.val_subset),
            ("test", datamodule.test_subset),
        ]:
            config[f"{name}_subset"] = {
                "batch_size": subset_cfg.batch_size,
                "subset_name": subset_cfg.subset_name,
                "augmentations_cpu": copy.deepcopy(subset_cfg.augmentations_cpu),
                "augmentations_gpu": copy.deepcopy(subset_cfg.augmentations_gpu),
                "num_workers": subset_cfg.num_workers,
                "input_size": list(subset_cfg.input_size) if subset_cfg.input_size else None,
            }
        return config


__all__ = ["AnomalibAnomalyDetectionModel", "AnomalibClassificationModel", "Configurator"]
