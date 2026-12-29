# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import numpy as np
from getidata import LazyImage
from getidata.fields import ImageInfo, Subset
from loguru import logger
from numpy import ndarray

from app.datumaro_converter.domain import AnomalyDetectionImportExportSample, AnomalyDetectionTrainingSample
from app.datumaro_converter.utils import ShapeConverter
from app.models import DatasetItem, FullImage, Media, Polygon
from app.models.task import ANOMALY_ANOMALY_LABEL_INDEX, ANOMALY_NORMAL_LABEL_INDEX
from app.utils.typing import NDArrayFloat32

from .sample_factory import SampleFactory, SampleMode

AnomalyDetectionSample = AnomalyDetectionImportExportSample | AnomalyDetectionTrainingSample


class AnomalyDetectionSampleFactory(SampleFactory[AnomalyDetectionSample]):
    """Knows how to create anomaly detection samples."""

    _sample_type_map = {
        SampleMode.TRAINING: AnomalyDetectionTrainingSample,
        SampleMode.IMPORT_EXPORT: AnomalyDetectionImportExportSample,
    }

    def __create_sample_for_mode(
        self,
        dataset_item: DatasetItem,
        media: Media,
        media_path: str,
        label: int | None,
        polygons: NDArrayFloat32,
        user_reviewed: bool = False,
    ) -> AnomalyDetectionSample | None:
        subset = Subset[dataset_item.subset.name]
        match self._mode:
            case SampleMode.IMPORT_EXPORT:
                media_item, media_info = self._get_dm_media_with_info(media, media_path)
                return AnomalyDetectionImportExportSample(
                    id=str(dataset_item.id),
                    media=media_item,
                    media_info=media_info,
                    subset=subset,
                    label=label,
                    polygons=polygons,
                    user_reviewed=user_reviewed,
                )
            case SampleMode.TRAINING:
                return AnomalyDetectionTrainingSample(
                    id=str(dataset_item.id),
                    image=LazyImage(media_path),
                    image_info=ImageInfo(width=media.width, height=media.height),
                    subset=subset,
                    label=label,
                    polygons=polygons,
                )
            case _:
                raise ValueError(f"Unsupported sample mode: {self._mode}")

    def create_sample(  # noqa: C901, PLR0912
        self, dataset_item: DatasetItem, media: Media, media_path: str
    ) -> AnomalyDetectionSample | None:
        annotations = dataset_item.annotation_data
        if annotations is None:
            return self.__create_sample_for_mode(
                dataset_item,
                media,
                media_path,
                label=None,
                polygons=self._build_polygons([]),
                user_reviewed=False,
            )

        has_anomaly = False
        has_normal_full_image = False
        polygons: list[list[list[float]]] = []

        for annotation in annotations:
            labels = annotation.labels or []
            if len(labels) != 1:
                logger.warning("Expected exactly one label per annotation for dataset item {}", dataset_item.id)
                return None
            label_index = self._label_index.get_index(labels[0].id)
            if label_index not in (ANOMALY_NORMAL_LABEL_INDEX, ANOMALY_ANOMALY_LABEL_INDEX):
                logger.warning("Label not found for dataset item {}", dataset_item.id)
                return None

            match annotation.shape:
                case FullImage():
                    if label_index == ANOMALY_ANOMALY_LABEL_INDEX:
                        has_anomaly = True
                    else:
                        has_normal_full_image = True
                case Polygon():
                    if label_index == ANOMALY_ANOMALY_LABEL_INDEX:
                        has_anomaly = True
                        polygons.append(ShapeConverter.polygon_to_points(annotation.shape))
                    else:
                        logger.warning(
                            "Ignoring normal-labeled polygon annotation for anomaly dataset item {}",
                            dataset_item.id,
                        )
                case _:
                    logger.warning(
                        "Ignoring unsupported shape {} for anomaly dataset item {}",
                        type(annotation.shape).__name__,
                        dataset_item.id,
                    )

        if has_anomaly:
            label: int | None = ANOMALY_ANOMALY_LABEL_INDEX
        elif has_normal_full_image:
            label = ANOMALY_NORMAL_LABEL_INDEX
        else:
            label = None

        return self.__create_sample_for_mode(
            dataset_item=dataset_item,
            media=media,
            media_path=media_path,
            label=label,
            polygons=self._build_polygons(polygons),
            user_reviewed=label is not None,
        )

    @staticmethod
    def _build_polygons(polygons: Sequence[Sequence[Sequence[float]]]) -> ndarray:
        # Each polygon is a float32 array with dimension (num_vert, 2); since the number of vertices varies
        # between polygons, we need a ragged array (dtype=object) to stack the polygons.
        # While building this array, we must also avoid unwanted type conversions by numpy, hence the use of np.empty
        # and explicit assignment - trying to wrap the polygons simply with np.array([...], dtype=object) would cause
        # the outer array dtype to become float32 instead of object if all polygons have the same number of vertices.
        polygons_np = np.empty(len(polygons), dtype=object)
        polygons_np[:] = [np.asarray(polygon, dtype=np.float32) for polygon in polygons]
        return polygons_np
