# LibreYOLO Backend

This backend wraps the [LibreYOLO](https://github.com/LibreYOLO/libreyolo) library (MIT License) to train, evaluate, and export LibreYOLO models through getitune's unified engine interface.

## Licensing

LibreYOLO code is MIT-licensed. Model weights carry their own licenses; LibreYOLO26 weights are Apache-2.0, and individual families may have different upstream weight terms. Check the license of each model before commercial use.

## Supported Tasks

| Task                       | Description                                         | Status |
| -------------------------- | --------------------------------------------------- | ------ |
| Detection                  | Object detection with bounding boxes                | Supported |
| Multi-class Classification | Single-label image classification                   | Supported |
| Instance Segmentation      | Instance segmentation with masks and bounding boxes | Supported |
| Keypoint Detection         | Pose / keypoint detection                           | Planned |
| Semantic Segmentation      | Dense pixel-wise classification                     | Supported |

## Supported Models

| Model                                                                                    | Task                       | Variants |
| ---------------------------------------------------------------------------------------- | -------------------------- | -------- |
| [LibreYOLO26-N](./../../recipe/detection/libreyolo26_n.yaml)                              | Detection                  | `LibreYOLO26n` |
| [LibreYOLO26-S](./../../recipe/detection/libreyolo26_s.yaml)                              | Detection                  | `LibreYOLO26s` |
| [LibreYOLO26-M](./../../recipe/detection/libreyolo26_m.yaml)                              | Detection                  | `LibreYOLO26m` |
| [LibreYOLO26-L](./../../recipe/detection/libreyolo26_l.yaml)                              | Detection                  | `LibreYOLO26l` |
| [LibreYOLO26-XL](./../../recipe/detection/libreyolo26_xl.yaml)                            | Detection                  | `LibreYOLO26xl` |
| [LibreYOLO26-N Seg](./../../recipe/instance_segmentation/libreyolo26_n_seg.yaml) | Instance Segmentation      | `LibreYOLO26n-seg` |
| [LibreYOLO26-S Seg](./../../recipe/instance_segmentation/libreyolo26_s_seg.yaml) | Instance Segmentation      | `LibreYOLO26s-seg` |
| [LibreYOLO26-M Seg](./../../recipe/instance_segmentation/libreyolo26_m_seg.yaml) | Instance Segmentation      | `LibreYOLO26m-seg` |
| [LibreYOLO26-L Seg](./../../recipe/instance_segmentation/libreyolo26_l_seg.yaml) | Instance Segmentation      | `LibreYOLO26l-seg` |
| [LibreYOLO26-XL Seg](./../../recipe/instance_segmentation/libreyolo26_xl_seg.yaml) | Instance Segmentation      | `LibreYOLO26xl-seg` |
| [LibreYOLO26-N Cls](./../../recipe/classification/multi_class_cls/libreyolo26_n_cls.yaml) | Multi-class Classification | `LibreYOLO26n-cls` |
| [LibreYOLO26-S Cls](./../../recipe/classification/multi_class_cls/libreyolo26_s_cls.yaml) | Multi-class Classification | `LibreYOLO26s-cls` |
| [LibreYOLO26-M Cls](./../../recipe/classification/multi_class_cls/libreyolo26_m_cls.yaml) | Multi-class Classification | `LibreYOLO26m-cls` |
| [LibreYOLO26-L Cls](./../../recipe/classification/multi_class_cls/libreyolo26_l_cls.yaml) | Multi-class Classification | `LibreYOLO26l-cls` |
| [LibreYOLO26-XL Cls](./../../recipe/classification/multi_class_cls/libreyolo26_xl_cls.yaml) | Multi-class Classification | `LibreYOLO26xl-cls` |
| [LibreYOLO9-T](./../../recipe/detection/libreyolo9_t.yaml)                                | Detection                  | `LibreYOLO9t` |
| [LibreYOLO9-S](./../../recipe/detection/libreyolo9_s.yaml)                                | Detection                  | `LibreYOLO9s` |
| [LibreYOLO9-M](./../../recipe/detection/libreyolo9_m.yaml)                                | Detection                  | `LibreYOLO9m` |
| [LibreYOLO9-C](./../../recipe/detection/libreyolo9_c.yaml)                                | Detection                  | `LibreYOLO9c` |
| [LibreRTMDet-S](./../../recipe/detection/libreyolo_rtmdet_s.yaml)                         | Detection                  | `LibreRTMDets` |
| [LibrePICODET-S](./../../recipe/detection/libreyolo_picodet_s.yaml)                       | Detection                  | `LibrePICODETs` |
| [LibrePPYOLOE-S](./../../recipe/detection/libreyolo_ppyoloe_s.yaml)                       | Detection                  | `LibrePPYOLOEs` |
| [LibreSegformer-B0](./../../recipe/semantic_segmentation/libreyolo_segformer_b0.yaml)      | Semantic Segmentation      | `LibreSegformerb0-sem` |

The wrapper is family-agnostic: any trainable LibreYOLO family with a compatible task can be used by adding a recipe and an OpenVINO/ONNX post-processing decoder in `model_api`.

## Notes

- Training uses LibreYOLO's native data pipeline and augmentations. Geti datasets are materialized into LibreYOLO's dataset layout before training.
- Semantic segmentation support currently includes a LibreSegformer recipe; note that the hosted SegFormer ADE20K weights carry NVIDIA non-commercial terms (train from scratch for unrestricted use).
- Tiling and XAI are not supported by this backend.
- Exported OpenVINO/ONNX artifacts embed both getitune metadata (`model_info/*`) and LibreYOLO family metadata; `OVEngine` can evaluate and NNCF-quantize them.
- Install with `pip install "getitune[libreyolo]"`.
