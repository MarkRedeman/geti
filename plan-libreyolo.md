# Plan: Add LibreYOLO support to Geti

## Goal

Add first-class support for [LibreYOLO](https://github.com/LibreYOLO/libreyolo) models to Geti so that users can:

1. **Train** LibreYOLO models (LibreYOLO26, YOLOv9, and other trainable LibreYOLO families) on Geti datasets.
2. **Export** them to OpenVINO IR and ONNX with Geti metadata.
3. **Run optimized inference on Intel hardware** through OpenVINO (`OVEngine` evaluation, deployment, and NNCF INT8 quantization via `OVEngine.optimize()`).

The work has three parts:

- A new getitune training/export backend: `getitune.backend.libreyolo`.
- LibreYOLO wrappers in `libraries/model_api` so exported artifacts are understood by Geti's OpenVINO/ONNX inference stack.
- Application backend integration (model manifests, recipe mapping, config conversion, training/export/quantization flows).

The design is **family-agnostic**, not hard-coded to `libreyolo26`. LibreYOLO26 is the first supported family, but the backend accepts any compatible `libreyolo` checkpoint/model, and `model_api` exposes a decoder registry so more families can be added without changing the getitune or application code.

## Findings from `references/`

The codebases are now under `references/libreyolo/` and `references/libreyolo26/`.

### Which repository to depend on

- `references/libreyolo/` is the product library (MIT): model implementations (including `libreyolo/models/libreyolo26/`), training stack, checkpoints, export, inference backends, and CLI. **Depend on this package.**
- `references/libreyolo26/` is the research repo (Apache-2.0): architecture code, training configs, and benchmarks. Its `AGENT_GUIDE.md` says not to build products on it. Use it only as a reference for architecture details and recipe defaults (`configs/*/*.yaml`).

### What LibreYOLO provides

- **Model registry and loading**: `libreyolo.LibreYOLO(path_or_name, task=..., device=...)` resolves the family from checkpoint metadata (`model_family`, `size`, `task`, `nc`, `names`, `imgsz`, ...; see `references/libreyolo/docs/checkpoint_schema.md`).
- **Family groups** (`libreyolo/models/registry.py`):
  - `g0` flagship anchors: `yolo9`, `rfdetr`.
  - `g1` core trainable detectors: `libreyolo26`, `yolo9_e2e`, `yolo9_p2`, `ec`, `loopdvr`, `gtr`, `rtdetr`, `rtdetrv2`, `rtdetrv4`, `dfine`, `deim`, `deimv2`, `tinyformer`, `yolonas`.
  - `g2` supporting trainables: `yolox`, `yolo7`, `rtmdet`, `picodet`, `ppyoloe`, `fomo`, `ppliteseg`, `unet`, `ddrnet`, `segformer`, `lingbotvision`, `dinov2`, `nafnet`, `instanthmr`, `resnet`, `convnext`, `convnextv2`, `mobilenetv4`, `efficientnetv2`, `domedetr`, `vjepa2`.
  - `g3` inference-only specialists (for example `lwdetr`, `detr`, `deformable_detr`, `mask_rcnn`, `vit`, `hrnet`, `dekr`, classification and semantic families, etc.).
  - `g4` historical museum families.
- **Tasks relevant to Geti**: `detect`, `segment`, `pose`, `classify`, `semantic` (Geti has `DETECTION`, `INSTANCE_SEGMENTATION`, `KEYPOINT_DETECTION`, `MULTI_CLASS_CLS`, `SEMANTIC_SEGMENTATION`). `obb`, `panoptic`, depth/edge/etc. have no Geti project task type yet.
- **Training**: `model.train(data=..., epochs=..., batch=..., imgsz=..., lr0=..., device=..., project=..., name=..., exist_ok=..., callbacks=...)`. Trainable families use `TrainConfig` dataclasses and callbacks from `libreyolo/training/callbacks.py`.
  - Detection/segmentation/pose/obb: YOLO-format `data.yaml` (`path`, `train`, `val`, `names`, optional `annotations` COCO JSON, `kpt_shape` for pose; see `references/libreyolo/docs/dataset_schema.md`).
  - Classification: ImageFolder root with `train/<class>/` and `val/<class>/`; `data` is the dataset root.
  - Semantic: dense single-channel masks paired with images.
- **Artifacts**: `TrainingArtifactsCallback` writes `results.csv` / `summary.json` for opted-in families (LibreYOLO26 is opted in); checkpoints are written to `<save_dir>/weights/best.pt` / `last.pt`.
- **Export**: `model.export(format="onnx" | "openvino", ...)`:
  - ONNX export embeds LibreYOLO metadata (`model_family`, `size`, `task`, `supported_tasks`, `nc`, `names`, `imgsz`, preprocessing metadata, etc.) and can emit a sidecar `metadata.yaml` for OpenVINO.
  - Export support is tracked per family/task/format in `libreyolo/export/support.py` (`docs/export_support.md`); OpenVINO export is ONNX → OpenVINO conversion (`libreyolo/export/openvino.py`).
  - Output tensor schemas differ by family/task. LibreYOLO26 (non-classify) emits decoded pre-NMS outputs (`boxes`, `scores`, plus task-specific tensors); YOLOv9-style detectors emit `[B, 4+nc, N]` (optionally with embedded NMS); transformer detectors emit decoded boxes/logits; classifiers emit logits/probabilities; semantic segmenters emit dense logits; etc.
- **Licensing**: LibreYOLO code is MIT; LibreYOLO26 code/weights are Apache-2.0; individual weight licenses vary by family (some upstream weights are academic/non-commercial). Record the manifest `license` accurately per model; do not assume a single license for all families.
- **Intel/XPU gap**: LibreYOLO auto-device selection checks CUDA/MPS/CPU only; AMP/GradScaler is enabled only for CUDA (`_autocast_context` uses `"cuda"`), and several utilities contain CUDA-specific paths. Explicit `device="xpu"` will initialize a `torch.device("xpu")` but training will likely run FP32 without AMP; validate and, if needed, contribute small XPU fixes upstream. Intel **inference** is fully covered by the OpenVINO export/OVEngine path.

## Architecture

### 1. New getitune backend: `libraries/getitune/src/getitune/backend/libreyolo/`

Mirror the structure of `backend/ultralytics/`.

```
backend/libreyolo/
  __init__.py
  README.md                    # attribution, supported families/tasks, capabilities
  engine.py                    # LibreYOLOEngine(Engine)
  models/
    base.py                    # LibreYOLOModel wrapper around libreyolo model instances
    detection.py               # LibreYOLODetectionModel
    instance_segmentation.py   # LibreYOLOInstSegModel
    classification.py          # LibreYOLOClassificationModel (multi-class)
    keypoint_detection.py      # LibreYOLOKeypointDetectionModel (pose)
    semantic_segmentation.py   # LibreYOLOSemanticSegmentationModel
  exporter/
    exporter.py                # LibreYOLOModelExporter(ModelExporter)
  data/
    materializer.py            # Geti DataModule -> LibreYOLO dataset on disk
  tools/
    configurator.py            # recipe parsing, hyperparameter mapping, convert()
    utils.py                   # recipe dir, supported tasks, helper functions
  callbacks.py                 # Geti progress/CSV metrics adapter for LibreYOLO callbacks
```

**Model wrappers (`models/base.py` and task subclasses)**

- Accept `model_name` (local checkpoint path, model ref such as `LibreYOLO26s`, or a manifest-provided path), `label_info`, `data_input_params`, `imgsz`, `pretrained`, `task`/`libreyolo_task`, `extra_overrides`, `export_nms` (only for families that support embedded NMS).
- Instantiate the model lazily through `libreyolo` (`LibreYOLO(...)` or the concrete family class), with `nb_classes`/`names` from Geti `LabelInfo`.
- `load_checkpoint(path)` reloads weights from a `.pt` file (LibreYOLO checkpoint schema) for warm-start/resume.
- Expose `task` in both conventions: getitune task type and LibreYOLO canonical task (`detect`, `segment`, `pose`, `classify`, `semantic`).
- Provide `export_format` support checks based on LibreYOLO's family/task support matrix and raise actionable errors when a family/task is blocked for OpenVINO/ONNX.

**Configurator (`tools/configurator.py`)**

Same contract as `backend/ultralytics/tools/configurator.py`:

- `Configurator.convert(recipe_path, hyper_parameters)` returns a flat dict with `backend: "libreyolo"`, `task`, `model`, `data`, `training`, `export`, `max_epochs`.
- `apply_hyper_parameters()` maps Geti hyperparameters to LibreYOLO `train()` kwargs:
  - `learning_rate → lr0`, `max_epochs → epochs`, `batch_size → batch`, `weight_decay → weight_decay`, `input_size_height/width → imgsz` (square/rectangle as supported), `early_stopping → patience`, `scheduler.warmup → warmup_epochs` (or family equivalent), `gradient_clip → clip_max_norm`, `gradient_accumulation → nbs`, plus optimizer/seed/workers and augmentation knobs where supported.
  - Warn or reject parameters a family's trainer ignores (LibreYOLO has `get_unsupported_train_params` and augmentation specs; validate family support before passing kwargs).
- `create_model(label_info)`, `build_datamodule()`, `create_engine(...)` mirroring the Ultralytics configurator.

**Recipes**

Add `backend: libreyolo` recipes, starting with LibreYOLO26 and YOLOv9 (names must avoid collisions with existing Geti recipe names):

- `recipe/detection/libreyolo26_{n,s,m,l,xl}.yaml`
- `recipe/instance_segmentation/libreyolo26_{n,s,m,l,xl}_seg.yaml`
- `recipe/classification/multi_class_cls/libreyolo26_{n,s,m,l,xl}_cls.yaml`
- `recipe/keypoint_detection/libreyolo26_{n,s,m,l,xl}_pose.yaml` (phase 2)
- `recipe/detection/libreyolo9_{t,s,m,c}.yaml` (phase 1/2)
- More families can be added as additional YAML files only; no backend code changes per recipe.

Defaults come from `libreyolo/models/<family>/config.py` (for LibreYOLO26: detect epochs 100, batch 16, lr0 4e-4, weight_decay 0.05, optimizer `muadamw`, warmup 3; classify 224 px, epochs 50, batch 64, lr0 5e-4) and from `references/libreyolo26/configs/<task>/*.yaml` where useful.

**Engine (`engine.py`)**

`LibreYOLOEngine(Engine)`:

- `__init__(model, data, work_dir, device, checkpoint, train_args, export_args, **kwargs)`.
- `train(max_epochs, batch, lr0, patience, precision, callbacks, devices, **kwargs)`:
  - Materialize the Geti `DataModule` to a LibreYOLO dataset under `work_dir` (see Data bridge below).
  - Call `model.train(data=<materialized dataset>, epochs=max_epochs, batch=batch, imgsz=imgsz, lr0=lr0, device=<device string>, project=<work_dir>, name="train", exist_ok=True, callbacks=<Geti adapters>, **overrides)`.
  - Adapt `precision` to LibreYOLO's `amp`/`amp_dtype` where supported; accept and degrade gracefully on CPU/XPU.
  - Handle `devices` like Ultralytics engine (first device, log warning for multi-device).
  - Callback adapter forwards Geti progress (`_on_progress_update`, `_min_p`, `_max_p`) and emits an epoch summary; remaps LibreYOLO metric keys to standard Geti keys and writes `work_dir/csv/version_0/metrics.csv` (same location the application expects). Write `best_checkpoint.pt` pointer/copy from `<save_dir>/weights/best.pt`.
  - Return translated metric dict.
- `test(checkpoint=None, metric=None, callbacks=None, **kwargs)`:
  - Reload checkpoint if given.
  - Evaluate on the Geti `DataModule` using getitune metric callables (`metric(label_info)`) so PyTorch metrics match `OVEngine.test()` semantics; return `test/*` keys and support callbacks.
  - For detection/segmentation, mirror the Ultralytics backend's target-space handling (predictions and targets in the same letterboxed/input coordinate space) or run inference on raw dataset images and map to original coordinates; pick one and add parity tests against `model.val()` / OpenVINO variants.
- `predict(source/data/...)`: run LibreYOLO prediction on DataModule batches or a source; convert `libreyolo.Results` (`boxes.xyxy/conf/cls`, `masks`, `keypoints`, `probs`) to Getitune `Prediction`/`PredictionBatch` entities.
- `export(checkpoint, export_format, export_precision, export_nms, **kwargs)`:
  - Load checkpoint (explicit or best checkpoint).
  - Export via `LibreYOLOModelExporter`.
- `best_checkpoint`, `is_supported`, `from_config`, `work_dir`, `model`, `datamodule` match the `Engine` ABC and the Ultralytics engine conventions.
- Optional post-training confidence-threshold selection: use LibreYOLO's validation output (`metrics/best_conf` where available) or compute Getitune FMeasure on the validation split, then embed `confidence_threshold` in export metadata (same role as the Ultralytics engine).

**Data bridge (`data/materializer.py`)**

LibreYOLO trainers own their data loading and expect a dataset on disk. Materialize from the Geti `DataModule`/`VisionDataset` into `work_dir/libreyolo-dataset/` (cached per dataset/config where possible):

- **Detection**: symlink/copy images into `images/{train,val,test}`, write normalized YOLO `.txt` labels (`class cx cy w h`), and `data.yaml` with `path`, `train`, `val`, `names {0..N-1}`, `nc`. Or write COCO JSON annotations for both detection and segmentation.
- **Instance segmentation**: COCO JSON annotations with polygon/RLE masks (`annotations: {train: ..., val: ...}`) — prefer this over polygon approximation to preserve masks; verify LibreYOLO's COCO loader accepts the RLE format produced by Geti mask utilities.
- **Keypoint detection (pose)**: COCO keypoints JSON or YOLO pose labels plus `kpt_shape` in `data.yaml`.
- **Classification**: create `train/<sanitized_class_name>/` and `val/<sanitized_class_name>/` symlink trees (preserve class ordering; names in model metadata come from class folder names — ensure mapping matches `LabelInfo`).
- **Semantic segmentation**: write dense single-channel mask files alongside images in LibreYOLO's semantic dataset layout.
- Build the dataset from Geti annotations with the model's `LabelInfo` ordering; write a conversion report/log and fail clearly on unsupported annotation types (e.g., masks for detection-only dataset). Add unit tests using small synthetic Geti datasets and repo fixtures.

Note: materialization means training uses LibreYOLO's native augmentation pipeline rather than Geti's DataModule augmentations. Map supported augmentation knobs in the configurator (mosaic/mixup/etc.) from manifest/recipe settings, and document unsupported Geti augmentation toggles in manifests/README.

**Exporter (`exporter/exporter.py`)**

`LibreYOLOModelExporter(ModelExporter)` reuses Getitune's metadata/precision pipeline:

1. Call LibreYOLO `model.export(format="onnx", half=False, dynamic=False, batch=1, simplify=..., **family supported args)` to get an FP32 ONNX with LibreYOLO's family export wrapper and metadata; handle families where `nms=True` is supported/desired.
2. Embed Geti metadata with `TaskLevelExportParameters.to_metadata()` via `_postprocess_onnx_model` / `_postprocess_openvino_model` and extend it with LibreYOLO context:
   - `model_info/model_type`: getitune ModelAPI wrapper selector (see below).
   - `model_info/task_type`, `label_info`, `optimization_config`, thresholds, `nms_execute`, preprocessing parameters (`mean_values`, `scale_values`, `resize_type`, `pad_value`, `reverse_input_channels`, intensity fields).
   - LibreYOLO-specific keys copied from the exported model's metadata: `libreyolo_model_family`, `libreyolo_task`, `imgsz_h/w`, letterbox pad, channels, classification `interpolation`/`crop_pct`, pose keypoint metadata, etc. (keep the original metadata values in the artifact or in these keys so ModelAPI can reproduce preprocessing/postprocessing exactly).
3. Write ONNX at `<output_dir>/<base_name>.onnx`; for `ExportFormat.OPENVINO`, convert the same FP32 ONNX to IR (`openvino.convert_model`), embed the same metadata, save with `compress_to_fp16=(precision == FP16)` (matching the Ultralytics exporter pattern; no manual Cast nodes), and clean up intermediate files.
4. Write no LibreYOLO-only sidecar that conflicts with Geti metadata; either omit `metadata.yaml` (Lightning-style) or write a Geti-compatible one if the application requires `args` info. The embedded IR/ONNX metadata is the source of truth for `OVEngine`.
5. Fill `optimization_config` for NNCF PTQ (preset/ignored scope/advanced parameters) per family/task; start with defaults and tune with calibration experiments for LibreYOLO26 detection/segmentation.

**Dependencies/CI**

- Add `libreyolo` extra to `libraries/getitune/pyproject.toml` (e.g., `libreyolo[onnx]>=1.10,<2`), pin/configure via `[tool.uv.sources]` (PyPI version range or git rev; do not commit a dependency on `references/`), refresh `uv.lock`.
- Add `--extra libreyolo` to getitune `Justfile` venv/benchmark targets (alongside `ultralytics`), add `test-unit-libreyolo` recipe, and update CI workflow test matrix/extras.
- Add the extra to `application/backend/pyproject.toml` extras (`cpu`, `xpu`, `cuda` contain `getitune[...,ultralytics]`; add `libreyolo` if the app should ship it by default).
- Ensure `onnxsim`/`onnxruntime` required by LibreYOLO ONNX export coexist with getitune's pinned packages; check `[tool.uv]` exclude/override rules.

### 2. `libraries/model_api` LibreYOLO wrappers

This is required so `OVEngine.test()/predict()`, the app inference path, and INT8 evaluation can consume LibreYOLO exports.

**Current limitation**: LibreYOLO26's ONNX/IR outputs (`boxes` `[B,N,4]` xyxy pre-NMS, `scores` `[B,N,nc]` sigmoid, plus masks/keypoints/quality) do not match existing ModelAPI wrappers (`YOLO11` expects one `[1,4+nc,N]` xywh tensor; `YOLODETR` expects `[1,N,6]` normalized; `YOLO-seg` expects Ultralytics mask outputs). Other LibreYOLO families have their own output schemas.

**Design**:

- Add `libraries/model_api/src/model_api/models/libreyolo/` (package) plus wrappers registered by `__model__`:
  - `LibreYOLODetection` (subclass `DetectionModel`/`ImageModel` as appropriate)
  - `LibreYOLOClassification` (subclass `ClassificationModel`)
  - `LibreYOLOInstanceSegmentation` (instance segmentation result wrapper)
  - `LibreYOLOSemanticSegmentation` (subclass `SegmentationModel`)
  - `LibreYOLOKeypointDetection` (keypoint detection result wrapper)
  Each wrapper:
  - Reads embedded metadata (`model_info/libreyolo_*`, plus Geti `model_info/*`).
  - Implements metadata-driven preprocessing (letterbox pad placement, mean/std, channels, classification crop_pct/interpolation, semantic upsample/argmax, etc.) so OpenVINO/ONNX outputs match LibreYOLO PyTorch.
  - Dispatches postprocessing through a **family decoder registry**: `FAMILY_DECODERS[family]` -> callable returning ModelAPI `Result` objects. Unknown family raises an actionable error naming the supported decoder set.
  - Reuses existing ModelAPI utilities (`DetectionResult`, `_calculate_nms`, `ResizeMetadata`, etc.) and can delegate to existing wrapper classes internally where the output contract matches.
- Exporter sets `model_info/model_type` to one of the LibreYOLO model types above and embeds `libreyolo_model_family`/`libreyolo_task` and all family preprocessing metadata. Geti's `OVEngine` uses `task_type` to pick `OVModel` subclass and ModelAPI uses `model_type` to pick the wrapper.
- Decoder implementation approach: mirror `references/libreyolo/libreyolo/postprocess/*` and exported runtime parsing (`references/libreyolo/libreyolo/backends/base.py`, `backends/openvino.py`) in NumPy, using tests to compare ModelAPI results against LibreYOLO's own OpenVINO/PyTorch results on the same images.
- Start with decoders for:
  1. **LibreYOLO26** detect (plus classify in the same step; segment/pose in phase 2). Detection: boxes/scores output filtering, per-class candidate selection, class-aware NMS, undo letterbox, confidence/IoU thresholds from Geti metadata.
  2. **Generic classification** shared decoder for classifier families (logits/probs, `crop_pct`/`interpolation` preprocessing).
  3. **Generic semantic segmentation** shared decoder (dense logits → resize → soft/argmax).
  4. **YOLOv9/YOLOv9-E2E** detection (flagship CNN; standard `[B,4+nc,N]` or embedded-NMS contracts).
  5. Then add per-family decoders for the remaining trainable detection families as needed (see support matrix below).
- Add tests under `libraries/model_api/tests/unit/models/` using synthetic tensors / small exported fixtures; tests must not download large weights. Add `libraries/model_api/docs/source/models/libreyolo.md`.

### 3. Application backend integration (`application/backend/`)

- **Model manifests**: `app/supported_models/manifests/<task>/libreyolo26_*.yaml` (and later `yolo9_*.yaml`, etc.) with:
  - `id`, `name`, accurate `license` (MIT code / Apache-2.0 weights for LibreYOLO26; check each family's weight license), `pretrained_weights` (`source: direct_link`, URL/mirror, `sha_sum`), `description`, `stats`, `capabilities` (`tiling: false`, `xai: false` initially), `hyperparameters` (training/dataset preparation defaults).
- Add IDs to `RecipeResolver.TEMPLATE_ID_MAPPING` pointing to the new recipe paths.
- `GetiConfigConverter`: add `backend == "libreyolo"` branch (`_convert_libreyolo`) calling the getitune `LibreYOLO` Configurator `convert(recipe_path, hyper_parameters)`, then apply the same data transform/intensity mapping used by the Ultralytics path.
- `getitune_trainer.py`: treat `libreyolo` like `ultralytics` for weight loading (pass `checkpoint=weights_path`, set `pretrained=False`), keep model instantiation via `engine_cls.model_base_class` (jsonargparse), and keep generic `create_engine`, evaluation (`OVEngine` for OV/ONNX), export, and quantization flows unchanged. Verify callback parsing works with the LibreYOLO engine (accepts Lightning-style progress callbacks and extracts `_on_progress_update`).
- Update `model_recommendations.py` only if the team wants LibreYOLO26/YOLOv9 as recommended defaults (not required for initial support).
- Update `app/supported_models/attributions.py`/licenses as needed for new model attributions.
- Update documentation (`application/docs/models.md` or relevant model docs) via `geti-docs-update`; add `libraries/getitune/src/getitune/backend/libreyolo/README.md` with MIT attribution and supported matrix.

### 4. Support more than LibreYOLO26

Yes. The backend and exporter are family-agnostic; the only family-dependent work is the ModelAPI decoder and recipes/manifests.

**Backend/training side** works for any LibreYOLO trainable family in groups `g0`/`g1`/`g2` whose task maps to a Geti task:

| Geti task | LibreYOLO trainable families available (examples) |
| --- | --- |
| `DETECTION` | `libreyolo26`, `yolo9` (flagship), `yolo9_e2e`, `rfdetr`, `dfine`, `deim`, `deimv2`, `rtdetr`/`v2`/`v4`, `ec`, `yolonas`, `yolox`, `yolo7`, `rtmdet`, `picodet`, `ppyoloe`, `tinyformer`, `loopdvr`, `gtr`, `domedetr` |
| `INSTANCE_SEGMENTATION` | `libreyolo26` (segment), `rfdetr`, `dfine`, `ec`, `rtmdet`, `loopdvr`, `gtr` |
| `MULTI_CLASS_CLS` | `libreyolo26`, `resnet`, `convnext`, `convnextv2`, `mobilenetv4`, `efficientnetv2`, `dinov2`, `vjepa2` (plus inference-only classifiers if needed) |
| `KEYPOINT_DETECTION` | `libreyolo26` (pose), `rfdetr`, `dfine`, `ec`, `yolonas`, `loopdvr` |
| `SEMANTIC_SEGMENTATION` | `ddrnet`, `segformer`, `ppliteseg`, `unet`, `dfine`, `lingbotvision` (plus inference-only semantic families) |

**Inference side** requires a ModelAPI decoder per output schema. Plan tiers:

- **Tier 1 (initial deliverable)**:
  - LibreYOLO26 detection + classification.
  - Generic classification + semantic segmentation decoders (cover many families at once via shared output logic).
  - YOLOv9 detection (second flagship family, straight `[B,4+nc,N]` contract).
- **Tier 2 (after Tier 1 green)**:
  - LibreYOLO26 instance segmentation and pose decoders.
  - Shared DETR-style decoder (`rfdetr`, `dfine`, `deim`, `deimv2`, `rtdetr`/`v2`/`v4`, `ec`, `gtr`, `loopdvr`, `tinyformer`, `domedetr`) where output schemas converge; family-specific adjustments only when needed.
  - Anchor-based shared decoder (`yolox`, `yolonas`, `rtmdet`, `picodet`, `ppyoloe`, `yolo7`) for detection (and seg/pose variants where supported).
- **Tier 3**: remaining families per user demand; verify export support per family in `libreyolo/export/support.py` before advertising.

**Avoid duplication**: Geti already has native Lightning implementations/manifests for D-FINE, RF-DETR, DEIMv2, EdgeCrafter, etc. Do not replace those initially. Add LibreYOLO-backed manifests under new architecture IDs only for families not already represented, plus LibreYOLO26 and YOLOv9; a later consolidation decision can choose a single source of truth per model family.

## Phased implementation roadmap

### Phase 0 — Contract and spike (blocking, ~1-2 days)

- Add `libreyolo[onnx]` extra and update uv lock/venv recipes; verify import in getitune and model_api test environments.
- Verify LibreYOLO26s/detection and YOLOv9t: load checkpoint, train 1 epoch on a tiny Geti dataset via materialized `data.yaml`, export ONNX/OpenVINO, inspect output names/shapes/metadata. Confirm whether `device="xpu"` works or needs upstream fixes.
- Define shared contracts in code/docs:
  - Metadata key names (`model_info/model_type`, `libreyolo_*` keys) in getitune exporter and ModelAPI.
  - Recipe/config dict schema (`backend: libreyolo`, model/training/export sections).
  - ModelAPI decoder interface and module layout.
- Create a tiny exported ONNX/IR fixture (or a script that generates one from random/tiny weights) for ModelAPI unit tests.

### Phase 1 — LibreYOLO26 detection end-to-end

- getitune: backend model wrappers, configurator, engine train/test/predict/export, materializer for detection, callbacks, exporter with metadata, recipes for LibreYOLO26 detection sizes.
- model_api: `LibreYOLODetection` wrapper + LibreYOLO26 detection decoder; metadata-driven preprocessing; unit/parity tests.
- app backend: manifests, recipe resolver, config converter, trainer weight-loading handling.
- Acceptance:
  - `getitune` CLI train on a small detection dataset produces a checkpoint and `metrics.csv`; test/predict/export work.
  - `OVEngine.test()` on exported OpenVINO FP16 and ONNX matches the PyTorch variant within tolerance.
  - `OVEngine.optimize()` produces an INT8 IR that loads/evaluates on OpenVINO CPU; optional Intel GPU/NPU smoke.
  - App job path: create model revision from manifest → train → export OV/ONNX → evaluate variants → quantize INT8.

### Phase 2 — Classification + segmentation + pose, YOLOv9, generic decoders

- Add LibreYOLO26 classification and instance segmentation (and pose if Geti keypoint workflow is in scope).
- Add generic classification and semantic segmentation ModelAPI decoders and materializers.
- Add YOLOv9 detection backend recipe/manifests and ModelAPI decoder (Tier 1 completes).
- Acceptance: same pipeline checks for each task/family; classification has `crop_pct`/interpolation parity.

### Phase 3 — Broader family coverage, hardening, docs

- Add Tier 2 shared decoders and manifests for selected trainable families; benchmark/accuracy validation; update `benchmark_manifest` if desired.
- Consider XPU training support (upstream fixes if needed), optional QAT, embedded NMS where supported, tiling/XAI (only via Lightning port or future work), model recommendation updates, docs/attribution completion.
- Add integration tests/CI lanes for `libreyolo` backend and model_api LibreYOLO tests.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| LibreYOLO output schemas vary widely by family/task | Decoder registry in ModelAPI; implement tiered decoders from `libreyolo/postprocess/*` with parity tests; preflight blocked families/formats via `export/support.py`. |
| Data bridge materializes datasets (disk/symlink overhead, annotation conversion) | One-time conversion per run, symlink images, cache where safe; unit tests cover all Geti tasks; document unsupported annotation types. |
| LibreYOLO train() ignores/fails on some Geti hyperparameters or families | Configurator maps only supported knobs, logs ignored ones; family-specific recipe defaults; detect inference-only families up front. |
| XPU training limited upstream | Validate explicit `device="xpu"`; if broken, document CPU/CUDA training first and OV inference on Intel; contribute upstream device/AMP fixes. |
| API drift in fast-moving LibreYOLO (1.10) | Pin version range; keep wrapper surface thin; rely on public `LibreYOLO` API, callbacks, `export`, metadata; avoid copying internal code except ModelAPI postprocess ported with attribution/tests. |
| Weight licenses vary per family | Put accurate `license` in each manifest; do not advertise models with restrictive weight terms without review; include NOTICE/attribution. |
| Dependency conflicts (opencv/onnx/torch pins) | Resolve in Phase 0 in `uv.lock`; keep extras optional; ensure `onnxsim`/`onnxruntime` compatibility. |
| Application expects certain metrics/log files/checkpoints | Adapter writes `csv/version_0/metrics.csv`, exposes `best_checkpoint` as `.pt`, engine accepts `checkpoint`/`pretrained` like Ultralytics engine. |
| Do not duplicate/conflict with existing native Geti models | Keep native Lightning recipes/manifests; add LibreYOLO-backed entries only for new families/IDs; consolidate later if desired. |

## Verification

From `libraries/getitune/`:

- `just ruff-fix`, `just lint`
- `just test-unit -- tests/unit/backend/libreyolo`
- `just test-unit-openvino -- tests/unit/backend/openvino` (metadata/metadata-driven wrapper integration)
- `just test-unit-ultralytics` (no regression in sibling backend)
- Add a `libreyolo` unit target and run it; integration smoke test with tiny models/datasets on CPU.

From `libraries/model_api/`:

- `just test-unit -- tests/unit/models/test_libreyolo*`
- `just lint` (ruff/pyrefly as configured)

From `application/backend/`:

- `just lint`
- `just test-unit -- tests/unit/execution tests/unit/supported_models`
- Add converter/manifest tests for `backend: libreyolo`.

End-to-end acceptance script (Phase 1):

1. Build tiny Geti detection dataset fixture.
2. Create engine from `recipe/detection/libreyolo26_n.yaml` (or `_s`).
3. Train 1 epoch, run `test`/`predict`, export FP16 OpenVINO + ONNX.
4. Run `OVEngine.test()` on both exported artifacts and compare metrics to PyTorch.
5. Run `OVEngine.optimize()` for INT8 and evaluate the optimized model.

## Subagent delegation plan

Use subagents for implementation after this plan is approved. The plan is deliberately split by **disjoint file ownership** so agents can work in parallel with minimal merge conflicts.

### Preconditions (lead agent, before spawning)

1. Complete the Phase 0 contract/bootstrap (metadata keys, decoder interface, recipe/config schema, dependency entry) and commit it on the working branch.
2. Write this plan at repo root (`plan-libreyolo.md`) and point every subagent to it plus the relevant `AGENTS.md` files.
3. Ensure each agent works in its own git worktree/branch (per repo `AGENTS.md`) or at minimum owns disjoint paths; only the lead edits shared lock/integration files if agents are parallel.

### Workstreams

| Agent | Scope / owned paths | Depends on | Deliverables / verification |
| --- | --- | --- | --- |
| **W0 — Contracts & bootstrap** (lead or 1 agent, blocking) | `libraries/getitune/pyproject.toml`, `uv.lock`, `Justfile`, `libraries/getitune/src/getitune/backend/libreyolo/__init__.py` skeleton + contract doc, `libraries/model_api/src/model_api/models/libreyolo/` skeleton/interface, fixture generation script, `application/backend/pyproject.toml` extras | none | Dependencies resolve; metadata/recipe schema documented; import smoke tests pass. |
| **W1 — ModelAPI LibreYOLO wrappers** | `libraries/model_api/src/model_api/models/libreyolo/**`, `libraries/model_api/tests/unit/models/test_libreyolo*.py`, `libraries/model_api/docs/source/models/libreyolo.md` | W0 contracts + fixture | LibreYOLO26 detection + generic classification/semantic wrappers; libreyolo26 decoder; parity/unit tests pass; lint model_api. Can run in parallel with W2–W4. |
| **W2 — getitune training backend** | `libraries/getitune/src/getitune/backend/libreyolo/models/**`, `backend/libreyolo/tools/**`, `backend/libreyolo/engine.py`, `backend/libreyolo/data/**`, `backend/libreyolo/callbacks.py`, `backend/libreyolo/README.md`, new `recipe/**/libreyolo*.yaml`, `tests/unit/backend/libreyolo/**` | W0 contracts | Wrappers/configurator/recipes/engine/materializer/callbacks; unit tests with mocked or tiny model; `just lint` + `just test-unit -- tests/unit/backend/libreyolo`. Split into W2a (models/configurator/recipes) and W2b (engine/materializer/callbacks) only if contract for both is fixed in W0; W2b mocks the model interface. |
| **W3 — getitune exporter** | `libraries/getitune/src/getitune/backend/libreyolo/exporter/**`, `tests/unit/backend/libreyolo/exporter/**` | W0 metadata contract; W2 model wrapper interface (mockable) | `LibreYOLOModelExporter` embeds Geti + LibreYOLO metadata for ONNX/OpenVINO FP32/FP16; unit tests with fake export artifacts and metadata assertions; lint/test. |
| **W4 — Application backend integration** | `application/backend/app/supported_models/manifests/**` (new libreyolo YAMLs), `app/execution/common/recipe_resolver.py`, `app/execution/common/geti_config_converter.py`, `app/execution/training/getitune_trainer.py`, matching unit tests, license/attribution updates | W0 recipe/config contract (exact recipe paths + config dict) | Manifests + resolver entries + converter branch + trainer weight-loading; app unit tests and lint; can run in parallel if W0 fixes recipe paths/IDs. |
| **W5 — Integration & end-to-end verification** (lead or 1 agent after merge) | Cross-component glue only; no new feature files unless fixing integration | W1–W4 merged | Run all unit/lint targets; run Phase 1 CPU end-to-end (train 1 epoch on tiny fixture → export OV/ONNX → `OVEngine.test` → `OVEngine.optimize` → evaluate); fix glue bugs and report. |
| **Follow-on waves — extra families/tasks** | One agent per family group or task once framework is green: e.g. `model_api` decoders per family file; recipes/manifests per family; independent files | Tier 1 merged | Each agent adds decoder + tests + recipe/manifest entries; parity tests against libreyolo outputs; parent integrates. |

### Parallelism and merge strategy

- **Wave 1** (after W0): launch W1, W2, W3, W4 in parallel (4 agents) if using separate worktrees; if forced into one worktree, run W1, W2, W4 in parallel and W3 after W2 (or give W3 only `exporter/` and mock model). W2 is the largest; if an agent budget/turn limit is a concern, split W2a/W2b after contracts.
- **No two agents edit the same file.** In particular `pyproject.toml`/`uv.lock`/`Justfile` belong to W0; `recipe_resolver.py`/`geti_config_converter.py`/`getitune_trainer.py` belong to W4; ModelAPI package files belong to W1. Shared integration changes are done by W5.
- Merge order: W0 → W2 (training) → W3 (exporter) → W1 (model_api) → W4 (app) → W5; resolve conflicts/rebase small diffs in the lead agent. Run each workstream's focused tests before merge and the full set in W5.
- Never modify `references/libreyolo` or `references/libreyolo26`; they are read-only upstream references. If a bug blocks work, document it and work around or report, do not patch the reference clones.

### Subagent prompt template

Each subagent receives a fresh context, so include:

1. Repo path, plan file location (`plan-libreyolo.md`), relevant `AGENTS.md` files, and reference files to read:
   - Getitune backend: `libraries/getitune/src/getitune/backend/ultralytics/**`, `backend/openvino/models/**`, `types/export.py`.
   - ModelAPI: `libraries/model_api/src/model_api/models/yolo.py`, `yolo_detr.py`, `detection_model.py`, `references/libreyolo/libreyolo/postprocess/libreyolo26.py`, `references/libreyolo/libreyolo/backends/base.py`.
   - App integration: `application/backend/app/execution/common/geti_config_converter.py`, `recipe_resolver.py`, `training/getitune_trainer.py`, existing YOLO26 manifests.
2. Exact owned paths (write only inside these) and shared contracts from W0 (metadata keys, interfaces, recipe paths/IDs).
3. Definition of done: files added/updated, unit tests added, focused commands run and results reported, known limitations stated, no edits to references or files owned by other agents.
4. Instructions to avoid broad refactors and to use existing patterns (Ultralytics backend for configurator/engine shape, existing ModelAPI `Result` types/utilities, existing app manifest schema).
5. Return summary format: changed files, tests run with pass/fail, unresolved questions/blockers.

Because fresh subagents cannot see this conversation, point them to `plan-libreyolo.md` and, when needed, paste the exact contract snippets into their prompt.

## Open decisions for the lead

1. **Initial released task scope**: Phase 1 detection only vs detection + classification. Recommendation: detection + classification in Phase 1 (classification decoder is shared and low-cost), segmentation/pose in Phase 2.
2. **Model manifest defaults**: which LibreYOLO26 sizes to expose initially (recommend all `n/s/m/l/xl` detection; classification all; seg/pose as tasks land) and whether to also expose YOLOv9 immediately (recommend Tier 1).
3. **XPU training**: whether Intel XPU training is a hard requirement for this PR or a follow-up; if hard, budget for upstream LibreYOLO XPU fixes/validation.
4. **Existing native models**: confirm we keep existing Lightning implementations for D-FINE/RF-DETR/DEIMv2/EdgeCrafter rather than replacing them with LibreYOLO-backed manifests in this change.
