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

```{eval-rst}
.. automodule:: model_api.models.anomalib
   :members:
   :undoc-members:
   :show-inheritance:
```
