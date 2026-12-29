# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import Any
from uuid import uuid4

import numpy as np
from getidata import LazyImage
from getidata.fields import Subset
from getidata.media import MediaInfo

from app.datumaro_converter import AnomalyDetectionImportExportSample
from app.models import AnnotationType


def _sample(**kwargs: Any) -> AnomalyDetectionImportExportSample:
    defaults: dict[str, Any] = {
        "id": str(uuid4()),
        "media": LazyImage("image.jpg"),
        "media_info": MediaInfo(100, 100),
        "subset": Subset.VALIDATION,
        "user_reviewed": True,
        "label": 0,
        "polygons": np.array([], dtype=object),
    }
    return AnomalyDetectionImportExportSample(**{**defaults, **kwargs})


def test_annotation_type_is_polygon() -> None:
    assert AnomalyDetectionImportExportSample.annotation_type() is AnnotationType.POLYGON


def test_annotations_count_includes_image_level_label_and_polygons() -> None:
    polygons = np.empty(2, dtype=object)
    polygons[:] = [
        np.asarray([[0, 0], [10, 0], [10, 10]], dtype=np.float32),
        np.asarray([[20, 20], [30, 20], [30, 30]], dtype=np.float32),
    ]

    assert _sample(label=0, polygons=polygons).annotations == 3
    assert _sample(label=1, polygons=polygons).annotations == 3
    assert _sample(label=1, polygons=np.array([], dtype=object)).annotations == 1
    assert _sample(label=None, polygons=polygons).annotations == 0
    assert _sample(label=1, polygons=polygons, user_reviewed=False).annotations == 0
