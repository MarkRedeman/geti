// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { getMockedJob } from 'mocks/mock-job';
import { HttpResponse } from 'msw';
import { render } from 'test-utils/render';

import { http } from '../../../../../api/utils';
import { server } from '../../../../../msw-node-setup';
import { ImportDatasetDialogProvider } from '../../../providers/import-dataset-dialog-provider.component';
import { ImportLabelMapping } from './import-label-mapping.component';
import { LABEL_MAPPING_FORM_ID } from './util';

const { getImportEntrySpy, updateImportEntrySpy } = rs.hoisted(() => ({
    getImportEntrySpy: rs.fn(),
    updateImportEntrySpy: rs.fn(),
}));

rs.mock('hooks/storage/use-import-dataset-as-new-project.hook', () => ({
    useImportDatasetAsNewProject: () => ({
        getImportEntry: getImportEntrySpy,
        updateImportEntry: updateImportEntrySpy,
    }),
}));

describe('ImportLabelMapping', () => {
    beforeEach(() => {
        rs.clearAllMocks();
    });

    const renderApp = (
        stagedDatasetId: string,
        datasetLabels: string[] = [],
        { withSubmitButton = false }: { withSubmitButton?: boolean } = {}
    ) => {
        server.use(
            http.get('/api/staged_datasets/{staged_dataset_id}', () => {
                return HttpResponse.json({
                    id: stagedDatasetId,
                    format: 'unknown',
                    compressed: true,
                    ready_for_export: false,
                    ready_for_import: true,
                    size: 10,
                    metadata: {
                        num_images: 10,
                        num_frames: 8,
                        num_videos: 1,
                        num_annotations: 5,
                        num_annotated_frames: 5,
                        num_annotated_images: 9,
                        annotation_type: 'polygon',
                        labels: datasetLabels,
                    },
                });
            })
        );

        render(
            <ImportDatasetDialogProvider>
                <ImportLabelMapping stagedDatasetId={stagedDatasetId} />
                {withSubmitButton && (
                    <button type='submit' form={LABEL_MAPPING_FORM_ID}>
                        Submit import
                    </button>
                )}
            </ImportDatasetDialogProvider>
        );
    };

    it('checks include unannotated by default', async () => {
        renderApp('staged-dataset-123');

        expect(await screen.findByRole('checkbox', { name: 'include unannotated' })).toBeChecked();
    });

    it('renders dataset labels from staged dataset', async () => {
        renderApp('staged-dataset-123', ['label-a', 'label-b', 'label-c']);

        expect(await screen.findByText('label-a')).toBeVisible();
        expect(await screen.findByText('label-b')).toBeVisible();
        expect(await screen.findByText('label-c')).toBeVisible();
    });

    it('hides dataset labels and submits default Normal/Anomaly labels for anomaly projects', async () => {
        const user = userEvent.setup();
        let capturedBody: Record<string, unknown> | undefined;

        getImportEntrySpy.mockReturnValue({
            step: 'labelMapping',
            project: { name: 'Anomaly Project', task_type: 'anomaly_detection' },
        });
        server.use(
            http.post('/api/jobs', async ({ request }) => {
                capturedBody = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json(getMockedJob({ job_id: 'job-1' }));
            })
        );

        renderApp('staged-dataset-123', ['Good', 'Defect'], { withSubmitButton: true });

        expect(await screen.findByRole('checkbox', { name: 'include unannotated' })).toBeChecked();
        expect(screen.queryByLabelText('Dataset labels')).not.toBeInTheDocument();
        expect(screen.queryByText('Good')).not.toBeInTheDocument();
        expect(screen.queryByText('Defect')).not.toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Submit import' }));

        await waitFor(() => expect(capturedBody).toBeDefined());
        expect(capturedBody).toMatchObject({
            job_type: 'import_dataset_as_new_project',
            staged_dataset_id: 'staged-dataset-123',
            parameters: {
                project: { name: 'Anomaly Project', task_type: 'anomaly_detection' },
                filters: { labels: ['Normal', 'Anomaly'], include_unannotated: true },
            },
        });
    });
});
