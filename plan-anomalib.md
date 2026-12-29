# Plan: Add Anomalib support to Geti

## Goal

Evaluate and plan first-class support for [Anomalib](https://github.com/open-edge-platform/anomalib) (`references/anomalib/`, v2.9.2, Apache-2.0) in Geti, reusing the concept from `plan-libreyolo.md`:

- a getitune training/export backend: `getitune.backend.anomalib`,
- ModelAPI inference wrappers that understand exported artifacts,
- export to ONNX and OpenVINO IR with Geti metadata,
- evaluation and NNCF INT8 quantization through `OVEngine`,
- application integration (recipes, manifests, config conversion, training/export/quantization flows).

Two integration options are considered:

1. **Option A — Anomaly detection as a binary classification task (Normal vs Anomalous)**, reusing Geti's existing `CLASSIFICATION` task.
2. **Option B — Full anomaly detection task**, adding a native `ANOMALY_DETECTION` task across getitune, ModelAPI, application backend, and UI.

---

## Findings from `references/anomalib/`

### What Anomalib provides

- **Framework**: PyTorch Lightning based. Models are `AnomalibModule`s (`LightningModule`) with built-in preprocessing, post-processing, thresholding, metrics, and visualization. Anomalib also has its own `Engine` (fit/train/validate/test/predict/export), CLI, loggers, and callbacks.
- **Models**: many image anomaly detection algorithms under `anomalib/models/image/` (`padim`, `patchcore`, `fastflow`, `efficient_ad`, `draem`, `reverse_distillation`, `cfa`, `cflow`, `csflow`, `dfkde`, `dfm`, `dsr`, `ganomaly`, `stfpm`, `uflow`, `super_add`, `supersimplenet`, `rad`, `glad`, `winclip`, `anomalydino`, `anomalyvfm`, `vlm_ad`, `foundad`, `dinomaly`, `glass`, `grdnet`, `mh_patchcore`, `patchflow`, etc.) plus video models. Also has pipelines (benchmark, tiled ensemble).
- **Heterogeneous learning modes**:
  - one-class / memory-bank models (`Padim`, `Patchcore`, ...) are fitted on normal images; no optimizer/epochs in the usual sense;
  - gradient-trained unsupervised models (`EfficientAd`, `Draem`, `ReverseDistillation`, ...) do normal training, often generating synthetic anomalies;
  - supervised models need labelled abnormal samples;
  - some models require extra optional dependencies (`clip`, `vlm`, `huggingface`) and a few explicitly refuse ONNX/OpenVINO export (`anomalyvfm`, `vlm_ad` override `to_onnx`/`to_openvino` to fail; `grdnet` has custom export).
- **Data**: `Folder` layout with normal/abnormal directories, or MVTec-style datasets with binary ground-truth masks (`train/good`, `test/good`, `test/bad`, `ground_truth/bad/*_mask.png`). Supports image-level and pixel-level evaluation. Classification tasks use ImageFolder layout with `train/<class>/`, `val/<class>/`.
- **Metrics and thresholds**: image-level and pixel-level AUROC, F1, PRO/AUPRO, threshold selection/calibration, post-processing with `image_threshold`, `pixel_threshold`, `normalization_scale`, and `task` (`classification`, `segmentation`, `detection`).
- **Export**:
  - `AnomalibModule.to_onnx()` / `to_openvino()` via `Engine.export(...)`;
  - ONNX uses the dynamo exporter (`dynamo=True`, requires `onnxscript`); supports static `input_size` or dynamic shapes;
  - OpenVINO export converts the ONNX model and optionally applies compression: `FP16`, `INT8`, `INT8_PTQ`, `INT8_ACQ` (latter two require a datamodule; ACQ requires a metric and `max_drop`);
  - outputs are typically a single anomaly map/score tensor or the four named outputs (`pred_score`, `pred_label`, `pred_mask`, `anomaly_map`) depending on model/export;
  - anomaly thresholds are **not** embedded in IR/ONNX by Anomalib itself; its `OpenVINOInferencer`/`BaseInferencer` relies on sidecar metadata/statistics.
- **Inference**: `OpenVINOInferencer` / `TorchInferencer` produce anomaly map, score, label, mask, boxes.
- **Dependencies** (v2.9.2): Python `>=3.11`, `lightning>=2.6,!=2.6.2,!=2.6.3`, `torchmetrics>=1.8.2`, `timm`, `torch>=2.10` in extras, `kornia`, `einops`, `scikit-image`, `imagecodecs`, `tifffile`, `freia`, `jsonargparse>=4.27.7,<4.47.0`, plus optional `openvino`/`nncf`/`onnx`/`onnxscript` extra.
  - Getitune already pins Python `>=3.11.5,<3.15`, `torch 2.14`, `lightning~=2.6.6`, `timm 1.0.31`, `kornia~=0.8.2`, `einops 0.8.1`, `jsonargparse 4.35.0`, `onnxscript 0.6.2`, `openvino~=2026.5.0`, `onnx==1.22.0`; most version constraints are compatible. New transitive dependencies (`scikit-image`, `freia`, `imagecodecs`, `platformdirs`, `rich_argparse`, `docstring_parser`) still need lock/version resolution.

### Current Geti gaps

- **No anomaly task**:
  - getitune `TaskType` only has classification, detection, keypoint detection, instance segmentation, semantic segmentation;
  - application `TaskType` only has `CLASSIFICATION`, `DETECTION`, `INSTANCE_SEGMENTATION`;
  - UI project creation, dataset services, datumaro import/export, job export formats, prediction conversion, and visualization are all structured around those three tasks.
- **Existing anomaly code is legacy OTX-era**:
  - `libraries/model_api/src/model_api/models/anomaly.py` defines `AnomalyDetection`, returning `AnomalyResult` with `anomaly_map`, `pred_score`, `pred_label`, `pred_mask`, `pred_boxes`;
  - it expects thresholds/labels via model API configuration parameters (`ParameterRegistry.ANOMALY` / `LABELS`), not embedded IR/ONNX metadata;
  - it supports a single output tensor or four named outputs;
  - `AnomalyResult`/`AnomalyScene` exist in ModelAPI, but Geti's `OVEngine` has no anomaly task mapping and Geti's application prediction converter/visualizer only handle `ClassificationResult`, `DetectionResult`, `InstanceSegmentationResult`.
- **Getitune OVEngine** derives `TaskType` from IR/ONNX metadata for classification/detection/instance segmentation/keypoint/semantic segmentation only; no anomaly task type or anomaly OV model class.
- **Application manifest schema** validates `BenchmarkMetrics` by task (`imagenet_top1_accuracy` for classification with direct-link weights; `coco_map_50_95` for detection/segmentation). There are no anomaly benchmark metrics (e.g. image AUROC, pixel AUROC), and manifests live in task-specific directories.
- **Geti annotation primitives** are `Rectangle`, `Polygon`, `FullImage`; there is no raster mask shape. Pixel-level anomaly ground truth would need to be represented with polygons (rasterized to masks during data conversion) or a new mask shape if required.
- **Data loader differences**: getitune datasets consume Geti/Datumaro datasets through `DataModule`/`VisionDataset`; Anomalib owns its `AnomalibDataModule`/`Folder` data loading and augmentation pipeline, so a dataset materializer is needed, like the LibreYOLO plan.

---

## Option A — Anomaly detection as binary classification (Normal vs Anomalous)

### Concept

Model anomaly detection as an ordinary Geti classification project with two exclusive labels, e.g. `Normal` and `Anomaly`. Anomalib models are wrapped so that:

- fitting/training uses normal images from the training subset (and optionally abnormal images for supervised models);
- inference returns a classification prediction (`ClassificationResult`) for the two labels, derived from the anomaly score and calibrated threshold;
- model evaluation uses Geti classification metrics (accuracy/F1/confusion matrix; optionally add image AUROC to classification metrics);
- the existing classification UI, dataset import/export, training job UI, model comparison, deployment, and streaming paths work unchanged.

Optional sub-variant: use Geti **multi-label classification** with a single `Anomaly` label instead of two exclusive labels. This maps a single anomaly probability directly to a threshold without needing `Normal`/`Anomaly` ordering. Recommendation if Option A is chosen: multiclass `Normal`/`Anomaly` (well-tested classic flow), with an explicit contract that the two labels are ordered `[Normal, Anomaly]` and validated by the backend/recipe.

### Architecture and changes

#### getitune

- New backend `getitune.backend.anomalib` (same shape as `backend/ultralytics` and the LibreYOLO plan):
  - `engine.py`: engine that adapts Getitune's `Engine` interface and delegates fit/train/validate/test/predict/export to Anomalib's `Engine`/module APIs.
  - `models/`: wrappers around Anomalib modules with capability metadata: learning type (one-class/fit vs trained), required/optional deps, supported export formats, static/dynamic input support, image-level vs pixel-level outputs, default input size, and whether anomalous training images are required/used.
  - `tools/configurator.py`: parse `backend: anomalib` recipes, map Geti hyperparameters to Anomalib model/trainer/engine args, reject or warn on unsupported parameters per model. For memory-bank models, `max_epochs`/LR/optimizer are not applicable; `fit` is exposed as a single "training" phase so existing job progress/checkpoint flows still complete.
  - `data/materializer.py`: convert Geti multiclass classification dataset to Anomalib `Folder`:
    - training subset: normal images into `train/good` for one-class models (ignore/warn on anomalous train images for one-class; use both classes for supervised models), abnormal images into `train/bad` only when supported;
    - validation/test subsets: `good` and `bad` directories from labels;
    - class name resolution (`Normal`/`Anomaly`, case-insensitive, or label index order);
    - no pixel masks available under the classification task, so pixel-level ground truth is not materialized and pixel metrics are unavailable.
  - `exporter/exporter.py`: export FP32 ONNX with Anomalib (dynamo exporter), optionally OpenVINO IR, embed Geti classification metadata and anomaly threshold metadata (`image_threshold`, `normalization_scale`, labels, preprocessing). Convert to FP16 via `compress_to_fp16` for IR; INT8 via Getitune's existing NNCF path (`OVEngine.optimize()`), using the materialized normal/validation dataset for calibration.
  - `callbacks.py` / metric adapter: write `csv/version_0/metrics.csv`, expose best checkpoint (`.ckpt`/path handling), map Anomalib's metrics into Geti terminology. Decide whether to expose Anomalib's image AUROC/F1 in metrics.csv in addition to Geti classification metrics; the Geti engine's `test()` should return metrics compatible with the app/classification task (accuracy/F1) plus optional anomaly metrics.
  - Recipes under `libraries/getitune/src/getitune/recipe/classification/multi_class_cls/` (e.g. `anomalib_padim.yaml`, `anomalib_patchcore.yaml`, `anomalib_efficient_ad.yaml`), with `backend: anomalib`.

- Threshold/binary mapping:
  - Anomalib produces an anomaly score, not class logits. Normalize to `p_anomaly = clip((score - (threshold - normalization_scale/2)) / normalization_scale, 0, 1)` (consistent with `AnomalyDetection._normalize`), predict `Anomaly` when `p_anomaly >= 0.5`, and derive confidence = `max(p_anomaly, 1 - p_anomaly)`.
  - Thresholds are calibrated on the validation subset (Anomalib's validation/F1-optimal threshold) and embedded in export metadata so inference is reproducible and does not require sidecar files.
  - Document that this confidence is a calibrated anomaly probability, not a supervised classifier softmax.

#### ModelAPI / OpenVINO

- Existing `AnomalyDetection` returns `AnomalyResult`, which Geti's classification path does not consume. Add an **Option A adapter wrapper** (e.g. `AnomalibClassification`, registered as its own `model_type`) that:
  - reuses the anomaly inference logic (metadata-driven preprocessing, anomaly score/map extraction);
  - reads embedded Geti labels + thresholds;
  - returns a standard `ClassificationResult` with two class entries (`Normal`, `Anomaly`) and confidence derived from the normalized anomaly score;
  - keeps preprocessing (resize/mean/std/channel order) aligned with Anomalib and Getitune's metadata.
- Keep `AnomalyDetection`/`AnomalyResult` intact for Option B; do not overload `AnomalyResult` into classification paths except through the adapter.
- Tests: parity against Anomalib's `OpenVINOInferencer` / PyTorch results on sample images (scores, labels, threshold mapping).

#### Application backend

- Manifests under `application/backend/app/supported_models/manifests/classification/` with `task: classification`, accurate license, descriptions, capabilities, hyperparameters. Note the manifest validator requires `imagenet_top1_accuracy` for direct-link weights:
  - for timm-backed models whose anomaly model is fitted from a timm backbone, `pretrained_weights.source: timm` avoids that requirement and is semantically accurate;
  - for published anomaly checkpoints with direct links, add anomaly benchmark fields (e.g. `image_auroc`, `pixel_auroc`) to `BenchmarkMetrics` or relax the validator for Anomalib entries. Prefer adding anomaly benchmark metrics because ImageNet top-1 is misleading.
- `RecipeResolver.TEMPLATE_ID_MAPPING`: add entries pointing to new recipes (classification recipe path), statuses/defaults.
- `GetiConfigConverter`: add `backend == "anomalib"` branch calling the getitune Anomalib `Configurator.convert(...)`; apply the shared transform/intensity mapping like other backends.
- `getitune_trainer.py`: pass checkpoints/weights to the Anomalib engine; handle Lightning `.ckpt` checkpoints and fit-only models; verify callback parsing accepts the anomalib engine and callback adapter.
- Dataset/model/evaluation/deployment APIs and UI require **no new task type** if classification flow is used. However, dataset users must create the two labels and split normal/anomaly correctly; UI should warn or docs must explain that training ignores anomalous images for one-class models.

### Option A pros and cons

**Pros**

- Fastest path to usable anomaly models: reuses project creation, classification dataset import/annotation, training jobs, evaluation, export, quantization, deployment, streaming, and UI.
- No new `TaskType`, no new dataset class, no datumaro schema changes, no UI task work, no new visualization path; application changes are approximately the same size as the LibreYOLO app integration (manifests + resolver + converter + trainer + maybe benchmark metrics).
- Shared backend/export/ModelAPI core is reusable later for Option B.
- Image-level pass/fail triage is useful on its own for many industrial inspection flows.
- Lower delivery risk and easier testing; the whole flow can be validated with existing classification e2e tests.
- Works with Geti's existing ONNX/OpenVINO evaluation (`OVEngine`) once the classification adapter wrapper is in place.

**Cons**

- **Semantics mismatch**: anomaly detection is unsupervised/one-class, while Geti classification is supervised multi-class. Users may expect to train on both classes; one-class models must ignore anomalous training images, and supervised models behave differently. Requires clear UX/docs and capability checks.
- **Loss of localization**: no anomaly maps/masks/heatmaps, no pixel-level ground truth, no pixel metrics (AUROC/PRO). Anomalib's strongest feature (pixel-level defect localization) is discarded at the Geti task level.
- **Threshold vs probability mismatch**: anomaly score thresholding is not a calibrated class probability; mapping to 2-class confidence is heuristic and can make accuracy/F1 depend strongly on threshold calibration. Existing classification metrics (accuracy/F1) are less informative than image AUROC; adding AUROC to classification metrics is a small extra change.
- **Label contract fragility**: requires exactly two labels in a known order or naming; user-created classification projects may use arbitrary labels/order. Backend must validate and produce actionable errors; existing classification UI does not know about the special semantics.
- **Training adapter complexity remains**: memory-bank models have no optimizer/epochs, but Geti job/UI/configurator assumes training epochs and hyperparameters; needs fit-mode handling and lifecycle/callback adaptation. App UI may display meaningless LR/batch controls for fit-only models.
- **Manifest/schema awkwardness**: benchmark metrics are ImageNet/COCO oriented; capabilities only xai/tiling; model cards cannot describe "anomaly" task naturally. Direct-link pretrained weights hit the ImageNet-top1 validator unless schema is extended.
- **Future churn**: a later full anomaly task would require replacing classification manifests/results with native anomaly results; classification-specific adapter code may need deprecation.

### Option A effort/risk

Moderate backend/ModelAPI effort (comparable to LibreYOLO Phase 1) plus anomalib-specific fit/train and checkpoint adaptation. Low application/UI effort. Main risks are threshold/probability semantics, fit-mode training weirdness, and manifest schema assumptions.

---

## Option B — Full anomaly detection task

### Concept

Add anomaly detection as a first-class Geti task, matching Anomalib's native semantics:

- New task type `ANOMALY_DETECTION` in getitune and application/UI.
- Project/dataset semantics: training images are normal; validation/test images can be normal or anomalous with optional pixel-level defect regions; no user-defined object classes (or optional special labels — product decision).
- Results include anomaly score, anomaly map/heatmap, predicted mask/regions, and thresholded label.
- Metrics: image-level and pixel-level AUROC, F1, PRO/AUPRO, threshold calibration.
- Model training supports both fit-only (PaDiM/PatchCore) and gradient-trained/supervised anomaly models.
- UI supports project creation, normal/anomaly dataset handling, defect mask annotation/import (via polygons or mask import), anomaly metrics, heatmap overlay in model evaluation and inference/streaming visualization.

### Architecture and changes

#### getitune

- `TaskType.ANOMALY_DETECTION` (name TBD) in `libraries/getitune/src/getitune/types/task.py`.
- New dataset class(es) / `DataModule` handling for anomaly data (e.g. `AnomalyDetectionDataset`):
  - image-level labels: normal / anomalous (fixed semantics; no free-form multi-class labels, or optional defect labels later);
  - optional pixel-level ground truth: rasterize Geti `Polygon` annotations into binary masks for anomalous images, ignore/normal mask for normal images;
  - train subset expected to be normal (optionally support supervised models that use anomalous train samples, gated by model capability);
  - validation/test subsets must contain both normal and anomalous items for meaningful metrics; validation of dataset composition produces actionable errors.
- New metrics in `getitune/metrics/`: image AUROC/F1, pixel AUROC/F1, PRO/AUPRO (port/use Anomalib metric implementations or torchmetrics/torchmetrics-compatible equivalents); metric callable selected by task.
- `getitune.backend.anomalib` engine:
  - native fit vs train handling (no fake epochs for memory-bank models, or explicit fit workflow);
  - materializer to Anomalib `Folder`/MVTec-style layout including masks;
  - `test()`/`predict()` return anomaly predictions converted to getitune `PredictionBatch`/anomaly entities (score, map, mask, label, regions);
  - threshold calibration on validation, embedding `image_threshold`, `pixel_threshold`, `normalization_scale` into export metadata;
  - `export()` embeds Geti metadata with new anomaly task type/model type (ModelAPI `AnomalyDetection` or updated wrapper), preprocessing, labels, thresholds, and anomaly-specific fields in `TaskLevelExportParameters`.
- Recipes under a new recipe directory for anomaly detection (e.g. `recipe/anomaly_detection/`), `backend: anomalib`, for Tier-1 models.
- `OVEngine`:
  - derive/accept new TaskType from IR/ONNX metadata;
  - add anomaly OV model class (or extend `OVModel`) that runs `model_api.AnomalyDetection`, converts `AnomalyResult` into getitune predictions/entities, prepares metric inputs for image/pixel AUROC/F1/PRO, and supports NNCF PTQ with anomaly calibration;
  - `TaskLevelExportParameters` extended with anomaly fields/thresholds.

#### ModelAPI

- Upgrade `AnomalyDetection` (or add a metadata-driven `AnomalibAnomalyDetection` alongside legacy):
  - read embedded Geti + Anomalib metadata (thresholds, normalization scale, labels, preprocessing, model type) rather than requiring external configuration;
  - support the output contracts of Tier-1 Anomalib models (single anomaly-map/score tensor or named outputs `pred_score`, `pred_label`, `pred_mask`, `anomaly_map`), with model/family metadata used to select post-processing;
  - ensure preprocessing parity with Anomalib (resize, normalization, channel order) and post-processing parity (normalize, thresholds, resize map/mask to original shape);
  - preserve `AnomalyResult` output and `AnomalyScene` visualization;
  - tests comparing against anomaly scores/maps/masks from `OpenVINOInferencer` and PyTorch inferencer.
- If classification-style wrappers from Option A exist, keep them separate/secondary; the native result is `AnomalyResult`.

#### Application backend

- Add `TaskType.ANOMALY_DETECTION` to `app/models/task.py`; update API schemas/project validation, services (`dataset_service`, `label_service`), datumaro conversion, dataset import/export formats, job definitions, model manifest validation/recommendations, and `getitune_converters` (`get_getitune_task_type_by_task`, `get_metric_by_task`, dataset class mapping).
- Dataset representation/open decisions:
  - how a project represents normal vs anomalous and pixel masks in Geti's annotation model (`FullImage`/`Polygon` labels, fixed labels, or new mask shape); how annotated defect regions map to image-level anomaly when masks are absent;
  - how import/export formats (e.g. MVTec/Folder, Datumaro) map normal/anomaly and ground-truth masks;
  - stored `task_type` is likely a string in DB (verify migrations); API/OpenAPI contract changes and regenerated UI typings are required.
- Model manifests:
  - new `manifests/anomaly_detection/` directory, schema task enum, new `BenchmarkMetrics` fields (image_auroc, pixel_auroc, possibly PRO/F1) and validator rules;
  - capabilities can describe image/pixel localization, fit vs trained models; hyperparameters for fit/train; recommendations optional;
  - licenses/attributions for Anomalib models and backbone weights.
- Prediction/data-collection/visualization:
  - `prediction_converter.py` handle `AnomalyResult` (predicted label/score, anomaly map, mask, boxes/regions; annotations/confidences);
  - `utils/visualization.py` and stream/scene visualization support heatmap/mask overlay (ModelAPI `AnomalyScene` exists but Geti app visualizers need integration);
  - evaluation metrics/plot data for anomaly metrics; model comparison.
- Documentation via `geti-docs-update`; API doc regenerated.

#### Application UI

- Project creation/task selection: new anomaly task, label/annotation semantics (likely fixed normal/anomaly or minimal label config), dataset guidance.
- Dataset gallery/upload/annotation: normal/anomaly state, defect polygon annotation or mask import, filtering by subset/label; existing annotator supports polygons/full-image, so a minimal flow can reuse it, but terminology and validation differ.
- Models/training: fit vs train modes, relevant hyperparameters only, progress/metrics (AUROC etc.) instead of classification/detection metrics.
- Evaluation and deployment/inference: anomaly map heatmap, score/label, threshold controls; streaming scenes.
- Regenerate OpenAPI TypeScript types; update unit/component tests.

### Option B pros and cons

**Pros**

- Semantically correct for unsupervised/one-class anomaly detection; supports normal-only training plus optional anomalous validation/test naturally.
- Unlocks pixel-level localization: anomaly maps, masks, heatmaps, region output, pixel AUROC/PRO, threshold controls; matches Anomalib's core value.
- Clean long-term platform design; extends to video/3D/tiled/VLM anomaly models and future model families without remapping into classification.
- Avoids the fragile two-label contract and heuristic probability/confidence mapping; image and pixel metrics are meaningful for anomaly detection.
- Model cards/manifests and evaluation UI present the right metrics/hyperparameters; fit-only models can be represented honestly.
- Avoids future migration churn from classification to anomaly task.

**Cons**

- Much larger cross-cutting effort: getitune task/dataset/metrics + backend, ModelAPI, application API/schema/dataset services/import/export/visualization, UI project creation/annotation/evaluation/deployment, OpenAPI/TS regeneration, docs, tests.
- Requires product decisions and design work before coding: label/annotation model for normal/anomaly and masks, project UX, import/export formats, dataset validation rules, metric UI, threshold configuration, upgrade/backward compatibility.
- UI/frontend and backend API work likely dominates schedule; more coordination and integration risk.
- Longer time to first usable model; more test surface (getitune, model_api, app backend, UI, e2e).
- Anomalib model heterogeneity (fit/train, export support, optional deps, VLM/CLIP models, quantization sensitivity) still needs the same capability matrix and tiering; adding a task does not remove that.
- Risk of scope creep (video anomaly detection, 3D, tiled ensemble, template/zero-shot models).

### Option B effort/risk

High cross-cutting effort, primarily in getitune task infrastructure and app/UI. Backend/ModelAPI/export work is still required and roughly comparable to Option A's core; the extra cost is the new task across the product. Highest risk is product/UX and API/UI breadth, not the model wrappers.

---

## Comparison

| Criterion | Option A: classification task | Option B: full anomaly task |
| --- | --- | --- |
| Time to usable models | Shorter: only backend/ModelAPI/app manifests+converter | Longer: new task across backend, UI, API, datumaro |
| Reuse of existing Geti flows | Very high: classification project/dataset/import/export/UI/eval/deploy | Low for project/dataset/UI; reuses generic model/export/engine infrastructure |
| Semantic fit | Poor-to-moderate: one-class training forced into supervised 2-class classification | High: native normal-only training + anomaly semantics |
| Pixel localization (maps/masks/heatmaps) | Not exposed | Native |
| Metrics | Classification accuracy/F1/confusion matrix; AUROC only if added | Image & pixel AUROC/F1/PRO, thresholds |
| Training fit/train heterogeneity | Still needs adapter; fake progress/epochs likely | Represented natively (fit vs train) |
| Geti task/API/UI changes | None (small manifest metric addition) | New task type, dataset/annotation, UI, API spec, visualization |
| Label contract | Fragile `Normal`/`Anomaly` ordering; users can create wrong labels | Fixed/semantic anomaly task; product-defined representation |
| Model manifest fit | Awkward (ImageNet top-1 validator, classification task) | Fits with new anomaly metrics/schema |
| Testing/verification | Narrower; existing classification tests reused | Broad: getitune + ModelAPI + app + UI + e2e |
| Future extensibility | Limited; localization requires migration to B | Clean extension path for more anomaly model types |
| Risk | Threshold/probability mismatch, hidden semantics, later churn | Scope/UX/API/UI risk, longer delivery |

---

## Recommendation

**Recommend Option B as the target architecture**: anomaly detection is a distinct task with different data, training, metrics, and output semantics; forcing it into classification loses localization and creates fragile label/threshold semantics that will need replacement later.

**If an image-level-only MVP is needed sooner**, treat Option A as a time-boxed interim exposure of a shared core:

1. Build the shared `anomalib` backend, capability matrix, data materializer, exporter, and metadata contract first — all are needed for either option.
2. For Option A, add only the classification adapter (`AnomalibClassification` wrapper returning `ClassificationResult`, classification manifests/recipes/converter branch). Keep the backend and exporter anomaly-native internally (generate `AnomalyResult`-compatible metadata) so Option B is additive rather than a rewrite.
3. Then add the native `ANOMALY_DETECTION` task, metrics, ModelAPI upgrade, app/UI flows, and manifests. Deprecate/remove the classification adapter or keep it as an explicit "classify as normal/anomaly" compatibility mode if useful.

Do **not** ship Option A as the only long-term design if pixel-level defect localization or proper anomaly metrics are product requirements.

---

## Shared core design (either option)

### Backend layout

```
libraries/getitune/src/getitune/backend/anomalib/
  __init__.py
  README.md                    # attribution, supported models/tasks, export matrix
  engine.py                    # AnomalibEngine(Engine): fit/train/test/predict/export
  models/
    base.py                    # wrapper around AnomalibModule classes
    capabilities.py            # learning type, export support, input sizes, pixel support
    # thin per-algorithm wrappers only where needed
  exporter/
    exporter.py                # ONNX/OpenVINO export + Geti/anomaly metadata embedding
  data/
    materializer.py            # Geti dataset -> anomalib Folder/MVTec layout
  tools/
    configurator.py            # recipe parsing, hyperparameter/capability validation
    utils.py
  callbacks.py                 # getitune progress/metrics.csv/checkpoint adapter
```

- **Algorithm-agnostic**: recipes select an anomalib model class + arguments; adding a model should normally require only a recipe/manifest entry and capability metadata. Models with custom export/serialization get capability flags and preflight errors.
- **Capability matrix** per model: `learning_type` (fit/one-class/supervised), `requires_training`, `supports_pixel`, `input_size`/dynamic support, export support (ONNX/OpenVINO), quantization constraints, optional dependency group, pretrained weight source/license.
- **Model tiers** (initial candidates; validate in Phase 0):
  - Tier 1: `Padim`, `Patchcore` (fit/one-class), `EfficientAd` (trained unsupervised) — small/medium, strong export/quantization story;
  - Tier 2: `Draem`, `ReverseDistillation`, `FastFlow`, `Cfa`, `Stfpm`, `Ganomaly` etc. as demand/licensing allows;
  - Exclude initially: VLM/CLIP/foundation models (`VlmAd`, `AnomalyVfm`, `WinClip`, `AnomalyDino`, `FoundAd`), video/3D models, benchmark/tiled-ensemble pipelines, and models with blocked export.
- **Data materializer**:
  - Option A: Geti classification labels -> anomalib Folder normal/abnormal dirs; one-class models use only normal training images.
  - Option B: Geti anomaly dataset (normal/anomaly subsets + polygon-derived masks) -> anomalib Folder/MVTec layout with `ground_truth` masks; cache under `work_dir/anomalib-dataset`, symlink media where possible.
  - Anomalib's augmentation pipeline is used rather than Geti augmentations; map only supported augmentation knobs or document the difference.
- **Checkpoint/export contract**:
  - Anomalib checkpoints are Lightning `.ckpt`; engine exposes `best_checkpoint` and handles loading for test/export.
  - Export graph through Anomalib ONNX/OpenVINO; then embed Geti `TaskLevelExportParameters` + anomaly metadata (thresholds, normalization scale, preprocessing, labels, model type/family, input shape) into ONNX metadata / IR `rt_info`. Do not rely on sidecar `metadata.json` for Geti inference.
  - ONNX export must use dynamo-compatible path and pinned `onnxscript`; verify static input size first (dynamic later).
  - Keep NNCF PTQ in Getitune's existing export/optimize pipeline; use materialized calibration data. Align with Anomalib's compression options rather than duplicating conflicting quantization logic.

### Dependencies/CI

- Add `anomalib[openvino]` extra to `libraries/getitune/pyproject.toml` (version range pinned to a tested 2.x, or git rev; do not depend on `references/anomalib`), refresh `uv.lock`, resolve new transitive deps (`scikit-image`, `freia`, `imagecodecs`, etc.) and optional model extras lazily.
- Add getitune venv/Justfile/CI lanes (`--extra anomalib`, `test-unit-anomalib`) and `application/backend` extras if the app ships Anomalib models by default.
- Keep optional model dependencies (CLIP/VLM/huggingface) out of the default install.

---

## Phased roadmap

### Phase 0 — Contracts and spike (blocking, ~2-3 days)

- Dependency spike: add `anomalib[openvino]`, resolve lockfile with getitune/application pins; verify import in getitune and model_api test envs.
- Model spike on CPU: `Padim` or `Patchcore` (fit) and `EfficientAd` (trained) on a tiny Folder dataset:
  - fit/train, validate/test; inspect checkpoint format, metrics, outputs, thresholds;
  - export ONNX (static size) and OpenVINO, inspect output names/shapes and metadata; confirm INT8 PTQ/NNCF flow;
  - verify threshold embedding and parity between PyTorch and exported inference.
- Decide Option A vs B (or A-then-B) and write down contracts:
  - metadata keys for Geti + anomaly (`task_type`, `model_type`, `image_threshold`, `pixel_threshold`, `normalization_scale`, preprocessing);
  - recipe/config dict schema for `backend: anomalib`;
  - dataset representation (classification labels vs anomaly task schema/polygon masks);
  - ModelAPI result contract (`ClassificationResult` adapter vs `AnomalyResult` native);
  - model capability matrix and Tier-1 list.
- Generate tiny synthetic exported ONNX/IR fixtures for ModelAPI tests (no large weight downloads).

### Phase 1 — Shared anomalib core (both options)

- getitune backend model wrappers/capability metadata/configurator/recipes, engine fit/train/test/predict/export, materializer, callbacks, exporter.
- ModelAPI anomaly inference update (metadata-driven preprocessing/thresholds, output parsing/parity) and, if Option A is in scope, classification adapter wrapper.
- Unit tests with tiny/synthetic data and fake/minimal models; export metadata assertions; parity tests for exported models.
- Acceptance: CLI fit/train → checkpoint + metrics.csv; test/predict/export ONNX + OpenVINO FP16; parity check against Anomalib inferencer.

### Phase 2a — Option A app integration (if chosen as bridge/MVP)

- Classification manifests (with benchmark metric handling), recipe resolver IDs, config converter `anomalib` branch, trainer checkpoint/fit handling.
- App unit tests; optional classification AUROC metric addition; docs explaining Normal/Anomaly contract and one-class training behavior.
- End-to-end classification job flow: project with two labels → train/fit → export → evaluate (`OVEngine`) → quantize INT8 → deploy/infer.

### Phase 2b — Option B full anomaly task

- getitune: `ANOMALY_DETECTION` task enum, anomaly dataset class, metrics, OVEngine anomaly model/task mapping, `TaskLevelExportParameters` anomaly fields, recipes.
- ModelAPI: native `AnomalyDetection` modernization + parity tests.
- App backend: TaskType, schemas, dataset services, datumaro import/export, job formats, manifests + benchmark metrics/schema, prediction converter, visualization, OpenAPI regen.
- UI: project creation/task, dataset/annotation flow, model training/eval metrics, inference visualization; component/unit tests.
- Acceptance: full anomaly project path with image + pixel metrics, heatmap/mask result, exported FP16/INT8 models, deployment/streaming.

### Phase 3 — Hardening and broader model coverage

- Validate more Tier-2 algorithms, dynamic inputs, model-specific preprocessing/postprocessing, quantization accuracy.
- Benchmark/accuracy validation, model recommendations, licenses/attributions, docs.
- Optional: tiled ensemble, video/3D/VLM models, supervised anomaly models, threshold UI controls.

---

## Subagent delegation plan

### Workstreams

| Agent | Scope / owned paths | Depends on | Deliverables |
| --- | --- | --- | --- |
| **W0 — Contracts & bootstrap** (blocking, lead or 1 agent) | `libraries/getitune/pyproject.toml`, `uv.lock`, Justfile, backend skeletons/contract docs, ModelAPI skeleton/metadata keys, fixture script, `application/backend/pyproject.toml` extras | none | Dependencies resolve; contracts documented; import smoke tests; tiny fixture generation |
| **W1 — getitune anomalib core** | `libraries/getitune/src/getitune/backend/anomalib/**` (models/capabilities/tools/data/callbacks/engine), `recipe/**/anomalib*.yaml`, `tests/unit/backend/anomalib/**`, README | W0 | Fit/train/test/predict/export engine, materializer, configurator/recipes, callbacks; unit tests + lint |
| **W2 — getitune exporter** | `libraries/getitune/src/getitune/backend/anomalib/exporter/**`, exporter tests | W0 metadata contract; W1 model wrapper interface | ONNX/OpenVINO export with embedded Geti + anomaly metadata; precision handling; KV tests |
| **W3 — ModelAPI anomaly wrapper** | `libraries/model_api/src/model_api/models/anomaly.py` and new package files, `tests/unit/models/test_anomal*.py`, docs | W0 contracts + fixture | Metadata-driven preprocessing/thresholds/output parsing; parity/unit tests; Option A adapter if in scope |
| **W4 — getitune Option B task (if B)** | `libraries/getitune/src/getitune/types/task.py`, datasets for anomaly, `libraries/getitune/src/getitune/metrics/**`, OpenVINO engine/models additions, related tests | W1/W2 contracts; Phase 0 product contract | Task type, dataset, metrics, OVEngine anomaly path; unit tests |
| **W5 — App Option A integration (if A bridge)** | classification manifests, `recipe_resolver.py`, `geti_config_converter.py`, `getitune_trainer.py`, manifest metric schema if needed, tests | W0/W1 recipe/config contract | Classification manifests/resolver/converter/trainer; app unit tests |
| **W6 — App Option B integration (solo B or after A bridge)** | `app/models/task.py`, schemas, dataset/label services, datumaro, import/export jobs, manifests schema/licenses, prediction converter, visualization, tests | W4 + product contract | New task in backend/API, manifests, prediction/visualization, docs/OpenAPI |
| **W7 — UI Option B (solo B)** | `application/ui/src/**` project creation, dataset/annotation, models/eval/inference; generated API types; tests | W6 API contract | UI support for anomaly task; OpenAPI TS regen; component tests |
| **W8 — Integration & e2e** (lead/agent after merge) | cross-component glue only | merged W1–W7 | Run unit/lint; Phase 0/1 e2e: fit/train tiny dataset → export ONNX/OV → OVEngine.test → NNCF INT8 → evaluate; Option B app e2e if applicable |

- Wave 1 after W0: W1, W2, W3, W5/W6 as applicable in parallel with disjoint paths; W4 depends on W1/W2 contracts; W7 depends on W6.
- No two agents edit the same file; shared lockfiles/Justfile/CI belong to W0. Never modify `references/anomalib` (read-only upstream reference).

### Subagent prompt template (critical points)

- Point each agent to `plan-anomalib.md`, relevant `AGENTS.md` files, and reference files:
  - getitune: `backend/ultralytics/**`, `backend/openvino/**`, `types/export.py`, `recipe/**`;
  - ModelAPI: `models/anomaly.py`, `models/classification.py`, `models/image_model.py`, `models/result/anomaly.py`, `references/anomalib/.../export_mixin/mixin.py`, `deploy/inferencers/`;
  - app: `execution/common/geti_config_converter.py`, `recipe_resolver.py`, `training/getitune_trainer.py`, `models/task.py`, `services/dataset_service.py`, existing manifests.
- State exact owned paths, exact metadata/recipe contracts from W0, definition of done (tests + focused commands run), known limitations, and no edits outside ownership/references.
- Return summary: changed files, tests run/results, blockers.

---

## Verification

### libraries/getitune

- `just lint` (ruff/type checks)
- `just test-unit -- tests/unit/backend/anomalib` (add `test-unit-anomalib` target if needed)
- `just test-unit-openvino` (OVEngine/metadata integration)
- regression: `just test-unit-ultralytics`
- CPU smoke: tiny dataset synthetic anomaly model fit/train 1 step/epoch, export ONNX + OpenVINO FP16/FP32, INT8 PTQ.

### libraries/model_api

- `just test-unit -- tests/unit/models/test_anomal*`
- `just lint`
- parity tests: ModelAPI outputs vs Anomalib `OpenVINOInferencer`/PyTorch on same images.

### application/backend & UI

- backend: `just lint`, `just test-unit -- tests/unit/execution tests/unit/supported_models` (+ converter/manifest tests, task/dataset tests for Option B)
- UI (Option B): `npm run lint`, `npm run type-check`, relevant unit/component tests; regenerate OpenAPI spec/typings when API contracts change.

### End-to-end acceptance (Option-dependent)

1. Build a tiny anomaly dataset fixture (normal train, normal+anomalous validation/test, masks for B).
2. Create engine from an anomalib recipe (Tier 1 fit and trained models).
3. Fit/train, test/predict, export FP16 OpenVINO + ONNX.
4. Run `OVEngine.test()` on both exported artifacts and compare to PyTorch/Anomalib inference within tolerance.
5. Run `OVEngine.optimize()` for INT8 and evaluate; smoke on CPU (and optionally Intel GPU/NPU).
6. Option A: classification project flow with Normal/Anomaly labels works end-to-end and visualizes class result.
7. Option B: anomaly project flow works end-to-end including image/pixel metrics and heatmap/mask visualization.

---

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Option A hides one-class semantics / fragile two-label contract | Validate label contract in backend, document clearly, restrict to dedicated manifests; prefer Option B for product parity |
| Threshold-to-class-probability mismatch | Calibrate thresholds on validation, embed thresholds/normalization scale, document heuristic, add image AUROC if possible |
| Anomalib deps conflict with getitune/application pins | Phase 0 lock resolution; optional extra; lazy optional model deps; pin tested anomalib version range |
| Heterogeneous learning types (fit vs train) and model export support | Capability matrix + preflight errors; Tier-1 allowlist; fit-mode engine support; tests per model |
| ONNX dynamo / dynamic shape / custom export failures | Validate static input export first; pin onnxscript/opset; capability flags; exclude unsupported models (VLM/CLIP/etc.) |
| Threshold/metadata not embedded by Anomalib | Getitune exporter embeds thresholds/preprocessing/model info into IR/ONNX; parity tests against OpenVINOInferencer |
| INT8 quantization accuracy loss (memory-bank/feature models) | Use validation calibration data via materializer; test PTQ; fallback FP16; allow per-model optimization config |
| Option B dataset/annotation/UI product ambiguity | Separate Phase 0 product contract; minimal first flow using existing Polygon/FullImage primitives; explicit open decisions |
| Option B seed/API/UI scope creep | Gate model set; defer video/3D/VLM/tiled/ensemble; phased roadmap and disjoint workstreams |
| App/UI metric and visualization gaps | Add anomaly metrics to manifest/metrics schema; integrate `AnomalyResult` in prediction converter and `AnomalyScene` visualization; UI heatmap component |
| Checkpoint best-selection/metric logging differences | Callback adapter remaps metrics, writes `metrics.csv` location expected by app, exposes best checkpoint; test app trainer path |

---

## Open decisions

1. **Option choice**: full anomaly task (B) vs classification bridge (A) vs staged A-then-B. Recommendation: B target, A only as optional time-boxed bridge built on shared core.
2. **Anomaly task dataset/annotation semantics (B)**:
   - fixed labels/`Normal`/`Anomaly` vs no user labels;
   - annotation representation for pixel defects: polygons rasterized to masks, full-image for image-level, or new raster-mask shape;
   - how normal-only training subsets are enforced/represented and how supervised models use anomalous train samples.
3. **If Option A**: multiclass `Normal`/`Anomaly` vs multilabel single `Anomaly` label; how strictly to enforce ordering/naming; whether to add AUROC to classification metrics.
4. **Initial model set and learning modes**: Tier-1 (`Padim`, `Patchcore`, `EfficientAd`), whether fit-only models are exposed in the app and how their training UI/job semantics look; which optional-dependency models to exclude.
5. **Input shapes/export**: static default input size vs dynamic shapes; which models support embedded NMS/boxes (anomaly detection boxes from masks) and ONNX/OpenVINO/INT8.
6. **Manifest metadata**: add anomaly benchmark metrics fields vs reuse/relax classification validator; license/weight-source policy for Anomalib backbones and checkpoints.
7. **Application labels/benchmark**: whether anomaly projects get model recommendations, XAI/tiling capabilities, and where manifests live; API/OpenAPI migration strategy.
8. **Quantization**: use Getitune NNCF PTQ only vs also expose Anomalib's INT8_PTQ/INT8_ACQ compression; calibration dataset selection.
