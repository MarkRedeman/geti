# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from app.models import Label, LabelReference, LabelUpdateInfo, Project, Task, TaskType
from app.services import LabelService


def _anomaly_project() -> tuple[Project, list[Label]]:
    project_id = uuid4()
    labels = [
        Label(id=uuid4(), project_id=project_id, name="Normal", color="#00FF00"),
        Label(id=uuid4(), project_id=project_id, name="Anomaly", color="#FF0000"),
    ]
    project = Project(
        id=project_id,
        name="Anomaly project",
        task=Task(task_type=TaskType.ANOMALY_DETECTION, labels=labels),
        active_pipeline=False,
        created_at=datetime.now(tz=UTC),
    )
    return project, labels


@pytest.fixture
def fxt_label_service() -> LabelService:
    return LabelService(db_session=MagicMock(spec=Session))


class TestAnomalyLabelUpdates:
    def test_rejects_adding_labels(self, fxt_label_service: LabelService) -> None:
        project, labels = _anomaly_project()
        new_label = Label(id=uuid4(), project_id=project.id, name="Extra", color="#0000FF")

        with (
            patch.object(LabelService, "list_all", return_value=labels),
            pytest.raises(ValueError, match="cannot be added or removed"),
        ):
            fxt_label_service.update_labels(project, labels_to_add=[new_label], labels_to_remove=[], labels_to_edit=[])

    def test_rejects_removing_labels(self, fxt_label_service: LabelService) -> None:
        project, labels = _anomaly_project()

        with (
            patch.object(LabelService, "list_all", return_value=labels),
            pytest.raises(ValueError, match="cannot be added or removed"),
        ):
            fxt_label_service.update_labels(
                project,
                labels_to_add=[],
                labels_to_remove=[LabelReference(id=labels[0].id)],
                labels_to_edit=[],
            )

    @pytest.mark.parametrize(
        "new_name",
        ["Cat", "Anomaly", "Defect"],
    )
    def test_rejects_invalid_rename(self, fxt_label_service: LabelService, new_name: str) -> None:
        project, labels = _anomaly_project()

        with (
            patch.object(LabelService, "list_all", return_value=labels),
            pytest.raises(ValueError, match="Anomaly detection"),
        ):
            fxt_label_service.update_labels(
                project,
                labels_to_add=[],
                labels_to_remove=[],
                labels_to_edit=[LabelUpdateInfo(id=labels[0].id, new_name=new_name)],
            )

    def test_allows_color_update_and_valid_rename(self, fxt_label_service: LabelService) -> None:
        project, labels = _anomaly_project()
        updated_labels = [
            labels[0].model_copy(update={"name": "Good", "color": "#123456"}),
            labels[1],
        ]

        with (
            patch.object(LabelService, "list_all", side_effect=[labels, updated_labels]),
            patch.object(LabelService, "_update_label") as mock_update,
        ):
            result = fxt_label_service.update_labels(
                project,
                labels_to_add=[],
                labels_to_remove=[],
                labels_to_edit=[LabelUpdateInfo(id=labels[0].id, new_name="Good", new_color="#123456")],
            )

        mock_update.assert_called_once_with(
            project_id=project.id,
            label_id=labels[0].id,
            new_name="Good",
            new_color="#123456",
            new_hotkey=None,
        )
        assert result == updated_labels
