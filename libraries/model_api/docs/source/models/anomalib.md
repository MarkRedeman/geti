# Anomalib Classification

`AnomalibClassification` exposes Anomalib anomaly models through the standard
classification result type (`ClassificationResult`), mapping the calibrated anomaly
score to two labels (`Normal` and `Anomaly` by default).

Thresholds, normalization scale, task, labels, and preprocessing are read from the
metadata embedded in the exported OpenVINO IR or ONNX model, so no sidecar
configuration is required. Explicit configuration passed to the wrapper still takes
precedence over embedded metadata.

The wrapper supports both Anomalib output contracts:

- a single anomaly map or scalar anomaly score tensor,
- the four named outputs `pred_score`, `pred_label`, `pred_mask`, and `anomaly_map`.

The anomaly score is converted to a probability with
`p_anomaly = clip((score - (image_threshold - normalization_scale / 2)) / normalization_scale, 0, 1)`.
`Normal` receives confidence `1 - p_anomaly` and `Anomaly` receives `p_anomaly`;
both labels are returned in `top_labels`, sorted by confidence.

# Anomalib Anomaly Detection

`AnomalibAnomalyDetection` is the native anomaly wrapper (Option B) for Anomalib
exports. It returns `AnomalyResult` with the spatial anomaly map and predicted mask
instead of a `ClassificationResult`.

Metadata is read from the exported model using the standard Geti `model_info`
keys (`model_type="AnomalibAnomalyDetection"`, `task_type="anomaly_detection"`,
`labels`, and preprocessing metadata) together with the Anomalib keys:

- `anomalib_model_name`, `anomalib_learning_type`, `anomalib_task`
- `anomalib_image_threshold`, `anomalib_pixel_threshold`
- `anomalib_normalization_scale`
- `anomalib_pixel_normalization_scale`
- `anomalib_outputs_normalized` (`"True"`/`"False"`)

Explicit configuration passed to the wrapper takes precedence over embedded
metadata. Labels default to `["Normal", "Anomaly"]`; when two custom labels are
provided, the normal and anomaly entries are resolved by name/tokens (for example
`Normal`/`Good`/`Background` versus `Anomaly`/`Defect`/`Bad`) or by order.

Two output contracts are supported:

- Four named outputs `pred_score`, `pred_label`, `pred_mask`, and `anomaly_map`.
  When `anomalib_outputs_normalized` is `True` (the default), `pred_score` and
  `anomaly_map` are already normalized to `[0, 1]`, `pred_score` is the anomaly
  probability (threshold `0.5`), and `pred_mask` is used as the binary mask.
- A single raw score or anomaly map tensor. Raw scores are calibrated with
  `p_anomaly = clip((raw_score - (image_threshold - normalization_scale / 2)) / normalization_scale, 0, 1)`.
  Raw anomaly maps are normalized the same way using `pixel_threshold` and
  `pixel_normalization_scale` (falling back to `normalization_scale` for older
  exports), then thresholded at `0.5` for the mask.

Result contract:

- `pred_score`: anomaly probability in `[0, 1]` (`1` is anomalous). This is **not**
  the confidence of the predicted label, unlike the legacy `AnomalyDetection`
  wrapper where `pred_score` is the confidence of the predicted class.
- `pred_label`: anomaly label when `pred_score >= 0.5`, otherwise the normal label.
- `anomaly_map`: uint8 map in `[0, 255]`, resized bilinearly to the original image
  shape.
- `pred_mask`: binary uint8 mask (`0`/`1`), resized with nearest-neighbor to the
  original image shape.
- `pred_boxes`: optional bounding boxes derived from mask contours when the mask
  contains anomaly pixels, otherwise `None`.

```{eval-rst}
.. automodule:: model_api.models.anomalib
   :members:
   :undoc-members:
   :show-inheritance:
```
