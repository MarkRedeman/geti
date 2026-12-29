# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4, uuid5

import polars as pl
import pytest

from app.models import Label, Project, Task, TaskType
from app.models.shape import FullImage, Polygon
from app.services import DatasetRevisionService


@pytest.fixture
def fxt_service(tmp_path: Path) -> DatasetRevisionService:
    return DatasetRevisionService(data_dir=tmp_path, db_session=MagicMock())


def _row(image: str) -> dict[str, Any]:
    return {"id": str(uuid4()), "image": image, "image_info": {"width": 5, "height": 4}, "subset": "training"}


class TestParseRevisionItemPath:
    @pytest.mark.parametrize("image", ["image.jpg", "subdir/image.jpg"])
    def test_path_inside_images_dir(self, fxt_service: DatasetRevisionService, tmp_path: Path, image: str) -> None:
        project_id, revision_id = uuid4(), uuid4()

        item = fxt_service._parse_revision_item_from_df_row_dict(
            project_id=project_id, dataset_revision_id=revision_id, df_revision_item=_row(image)
        )

        revision_dir = tmp_path / "projects" / str(project_id) / "dataset_revisions" / str(revision_id)
        assert item.image_path == (revision_dir / "images").resolve() / image

    @pytest.mark.parametrize(
        "image",
        [
            "../image.jpg",
            "../../../../outside.jpg",
            "subdir/../../image.jpg",
            "../images_evil/image.jpg",
            "/etc/passwd.jpg",
        ],
    )
    def test_path_outside_images_dir_rejected(self, fxt_service: DatasetRevisionService, image: str) -> None:
        with pytest.raises(ValueError, match="outside the images directory"):
            fxt_service._parse_revision_item_from_df_row_dict(
                project_id=uuid4(), dataset_revision_id=uuid4(), df_revision_item=_row(image)
            )

    def test_absolute_path_rejected(self, fxt_service: DatasetRevisionService, tmp_path: Path) -> None:
        # Built from tmp_path so it is absolute on every OS, including a drive letter on Windows
        absolute_image = str((tmp_path / "outside.jpg").resolve())

        with pytest.raises(ValueError, match="outside the images directory"):
            fxt_service._parse_revision_item_from_df_row_dict(
                project_id=uuid4(), dataset_revision_id=uuid4(), df_revision_item=_row(absolute_image)
            )

    def test_symlink_escaping_images_dir_rejected(self, fxt_service: DatasetRevisionService, tmp_path: Path) -> None:
        project_id, revision_id = uuid4(), uuid4()
        images_dir = tmp_path / "projects" / str(project_id) / "dataset_revisions" / str(revision_id) / "images"
        images_dir.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        try:
            (images_dir / "link").symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("Symlinks are not supported on this platform")

        with pytest.raises(ValueError, match="outside the images directory"):
            fxt_service._parse_revision_item_from_df_row_dict(
                project_id=project_id, dataset_revision_id=revision_id, df_revision_item=_row("link/image.jpg")
            )

    def test_symlinked_images_dir_escaping_revision_rejected(
        self, fxt_service: DatasetRevisionService, tmp_path: Path
    ) -> None:
        project_id, revision_id = uuid4(), uuid4()
        revision_dir = tmp_path / "projects" / str(project_id) / "dataset_revisions" / str(revision_id)
        revision_dir.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        try:
            (revision_dir / "images").symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("Symlinks are not supported on this platform")

        with pytest.raises(ValueError, match="outside the revision directory"):
            fxt_service._parse_revision_item_from_df_row_dict(
                project_id=project_id, dataset_revision_id=revision_id, df_revision_item=_row("image.jpg")
            )


class TestGetRevisionAnnotations:
    @staticmethod
    def _revision(
        tmp_path: Path,
        project_id,
        revision_id,
        item_id: str,
        label: int,
        polygons: list | None,
    ) -> None:
        revision_dir = tmp_path / "projects" / str(project_id) / "dataset_revisions" / str(revision_id)
        revision_dir.mkdir(parents=True)
        metadata = {"schema": {"categories": {"label": {"labels": ["Normal", "Anomaly"]}}}}
        (revision_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        pl.DataFrame(
            {
                "id": [item_id],
                "image": ["image.png"],
                "label": [label],
                "polygons": [polygons],
            }
        ).write_parquet(revision_dir / "data.parquet")

    @pytest.mark.parametrize(
        "label,polygons,expected_shapes",
        [
            (0, None, [FullImage]),
            (1, None, [FullImage]),
            (1, [[(1.0, 2.0), (3.0, 2.0), (3.0, 4.0)]], [FullImage, Polygon]),
        ],
    )
    def test_anomaly_revision_returns_full_image_and_polygons(
        self,
        fxt_service: DatasetRevisionService,
        tmp_path: Path,
        label: int,
        polygons: list | None,
        expected_shapes: list[type],
    ) -> None:
        project_id, revision_id, item_id = uuid4(), uuid4(), str(uuid4())
        self._revision(tmp_path, project_id, revision_id, item_id, label, polygons)
        task = Task(
            task_type=TaskType.ANOMALY_DETECTION,
            labels=[
                Label(id=uuid4(), name="Normal", color="#25A18E"),
                Label(id=uuid4(), name="Anomaly", color="#E96115"),
            ],
        )
        project = MagicMock(spec=Project)
        project.id = project_id
        project.task = task

        labels, annotations = fxt_service.get_revision_annotations(project, revision_id, item_id)

        assert [type(annotation.shape) for annotation in annotations] == expected_shapes
        assert annotations[0].labels[0].id == uuid5(revision_id, "Anomaly" if label else "Normal")
        assert labels[0].color == ("#E96115" if label else "#25A18E")
        assert all(annotation.labels[0].id == annotations[0].labels[0].id for annotation in annotations)
