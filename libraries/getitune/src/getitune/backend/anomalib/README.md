# Anomalib Backend

This backend integrates [Anomalib](https://github.com/open-edge-platform/anomalib)
(Apache-2.0, © Intel Corporation) as a Geti getitune backend.

The backend supports two integration modes:

- **Option A** (`task: MULTI_CLASS_CLS`) wraps Anomalib as binary
  Normal/Anomaly classification using `AnomalibClassificationModel` and the
  recipes under `recipe/classification/multi_class_cls/anomalib_*.yaml`.
- **Option B** (`task: ANOMALY_DETECTION`) exposes the native anomaly task with
  anomaly probabilities, anomaly maps/masks, and pixel-level ground truth using
  `AnomalibAnomalyDetectionModel` and the recipes under
  `recipe/anomaly_detection/anomalib_*.yaml`.

## Option A: Anomalib as binary classification

Anomalib models produce an anomaly score, not class logits. This backend exposes
them through Geti's existing multi-class classification flow by requiring a
two-label **Normal / Anomaly** contract:

- Label names are matched case-insensitively (`normal`, `good`, `background`,
  `ok`, `healthy` for Normal; `anomaly`, `anomalous`, `defect`, `bad`, `abnormal`
  for Anomaly). If the
  mapping is ambiguous, label index `0` is treated as Normal and index `1` as
  Anomaly with a warning.
- The anomaly score is converted to a two-class probability vector with the
  calibrated threshold and normalization scale:
  `p_anomaly = clip((score - (threshold - scale / 2)) / scale, 0, 1)`.
- One-class / fit-only models (`Padim`, `Patchcore`) use **normal training
  images only**; anomalous training images are ignored with a warning.
  Gradient-trained models also train on normal images (Anomalib's unsupervised
  algorithms); anomalous training images are written to `train/bad` when
  present but are not used by the Folder training split.
- Validation and test splits must each contain both normal and anomalous images.
- Option A is image-level only: anomaly maps/masks and pixel-level metrics are
  not exposed at the Geti task level (Anomalib still computes them internally
  and embeds pixel thresholds in export metadata for a future native anomaly
  task).

## Option B: Native anomaly detection

Native anomaly detection uses the `ANOMALY_DETECTION` task and
`AnomalibAnomalyDetectionModel`:

- Recipes live under `recipe/anomaly_detection/` (`anomalib_padim.yaml`,
  `anomalib_patchcore.yaml`, `anomalib_efficient_ad.yaml`, `anomalib_stfpm.yaml`,
  `anomalib_reverse_distillation.yaml`, `anomalib_fastflow.yaml`,
  `anomalib_cfa.yaml`, `anomalib_uflow.yaml`, `anomalib_ganomaly.yaml`,
  `anomalib_supersimplenet.yaml`) with `backend: anomalib`,
  `task: ANOMALY_DETECTION`, and model class path
  `getitune.backend.anomalib.models.anomaly.AnomalibAnomalyDetectionModel`.
- The same two-label Normal/Anomaly contract is validated via
  `labels.py`; non-two-label label info is rejected.
- Anomaly dataset items carry scalar labels `0` (normal) / `1` (anomalous) and
  optional pixel masks or polygons for anomalous images. The materializer
  writes normal images to `train/good`, and both classes to val/test plus
  `ground_truth/...` masks for anomalous images.
- `test()` evaluates the Geti test dataloader with Geti's
  `AnomalyDetectionMetricCallable`: anomaly probabilities in `[0, 1]`, labels
  `0`/`1`, predicted binary masks, and target masks from `batch.masks` when
  present. Returned metric keys are prefixed with `test/`.
- `predict()` returns `Prediction` entities with a scalar anomaly probability
  in `scores`, label `0`/`1` in `label`, and a 2D binary mask in `masks`.
- Training validation logs image-level and pixel-level AUROC metrics for threshold
  calibration/early stopping; final `test()` evaluation reports image/pixel AUROC
  and F1 metrics (pixel metrics are guarded when no ground-truth mask is available).
- Exported models set `model_type="AnomalibAnomalyDetection"`,
  `task_type="anomaly_detection"`, and `model_info/anomalib_task="anomaly_detection"`.

## Dataset materialization

Geti datasets store images in Datumaro/getidata. At train/test time the engine
materializes them (without Geti augmentations) into
`<work_dir>/anomalib-dataset`.

Option A (classification) layout:

```
train/good/
train/bad/      # only for non-fit models when anomalous train images exist
val/good/  val/bad/
test/good/ test/bad/
```

Option B (native anomaly detection) layout:

```
train/good/
val/good/   val/bad/
test/good/  test/bad/
ground_truth/val/bad/   # masks with the same filename stems as val/bad images
ground_truth/test/bad/  # masks with the same filename stems as test/bad images
```

Anomalous training images are ignored with a warning (only normal images are
used for training). Validation and test splits must each contain both normal
and anomalous images. Masks are rasterized from item masks or polygons
(binary 0/255 PNG) and a zero mask is written when no pixel annotation exists.

## Supported models

Model names are matched case-insensitively and ignore underscores/hyphens
(`EfficientAd` / `efficient_ad`).

| Model              | Learning type | Fit-only (one pass) | Notes        |
| ------------------ | ------------- | ------------------- | ------------ |
| `Padim`            | one-class     | yes                 | Tier 1       |
| `Patchcore`        | one-class     | yes                 | Tier 1       |
| `EfficientAd`      | train         | no                  | Tier 1       |
| `Draem`            | train         | no                  |              |
| `ReverseDistillation` | train      | no                  | Supported    |
| `Fastflow`         | train         | no                  | Supported    |
| `Cfa`              | train         | no                  | Supported    |
| `Cflow`            | train         | no                  |              |
| `Csflow`           | train         | no                  |              |
| `Dfkde`            | train         | no                  |              |
| `Dfm`              | train         | no                  |              |
| `Dsr`              | train         | no                  |              |
| `Ganomaly`         | train         | no                  | Supported    |
| `Stfpm`            | train         | no                  | Supported    |
| `Uflow`            | train         | no                  | Supported    |
| `SuperADD`         | train         | no                  |              |
| `Supersimplenet`   | train         | no                  | Supported    |
| `Rad`              | train         | no                  |              |
| `Glass`            | train         | no                  |              |
| `Dinomaly`         | train         | no                  |              |

VLM/CLIP/foundation models (`WinClip`, `AnomalyDINO`, `AnomalyVFM`, `VlmAd`,
`FoundAD`, `GRDNet`) are blocked with an actionable error in this release.

## Export metadata contract

The exporter exports ONNX/OpenVINO IR through Anomalib, then embeds standard
Geti `TaskLevelExportParameters` metadata plus:

| Key                                    | Meaning                                             |
| -------------------------------------- | --------------------------------------------------- |
| `model_info/anomalib_model_name`       | Configured Anomalib model name                      |
| `model_info/anomalib_learning_type`    | `one_class` or `train`                              |
| `model_info/anomalib_image_threshold`  | Raw image-level anomaly threshold                   |
| `model_info/anomalib_pixel_threshold`  | Raw pixel-level anomaly threshold                   |
| `model_info/anomalib_normalization_scale` | Image min-max scale used for normalization       |
| `model_info/anomalib_pixel_normalization_scale` | Pixel anomaly-map min-max scale used for normalization |
| `model_info/anomalib_task`             | `classification` (Option A) or `anomaly_detection` (Option B) |
| `model_info/anomalib_outputs_normalized` | `True` when exported scores are already post-processed (`pred_score` normalized); single-output raw exports are `False` |

Option A task-level export parameters use
`model_type="AnomalibClassification"`, `task_type="classification"`,
`multilabel=False`, `nms_execute=False`, `optimization_config={}`, and
`confidence_threshold` from export args (default `0.5`). Option B uses
`model_type="AnomalibAnomalyDetection"`, `task_type="anomaly_detection"`,
`multilabel=None`, `nms_execute=False`, `optimization_config={}`, and an
optional `confidence_threshold`. `OVEngine` derives the anomaly task from
`task_type="anomaly_detection"` metadata. Preprocessing defaults to
`DataInputParams(input_size=(imgsz, imgsz),
mean=(0, 0, 0), std=(1, 1, 1), intensity_config=IntensityConfig(mode="scale_to_unit",
storage_dtype="uint8"))`, `resize_mode="standard"`, `pad_value=0`, and
`swap_rgb=False`. No sidecar `metadata.yaml` is written.
