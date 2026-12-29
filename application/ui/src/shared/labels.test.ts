// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { Project } from '@/api/types';
import { getMockedProject } from 'mocks/mock-project';
import { renderHook } from 'test-utils/render';

import { useProjectLabelsWithEmptyLabel } from './labels';

const mockProject: { current: Project } = { current: getMockedProject() };

rs.mock('hooks/api/project.hook', () => ({
    useProject: () => ({ data: mockProject.current }),
}));

describe('useProjectLabelsWithEmptyLabel', () => {
    it('appends a no-object empty label for detection projects', () => {
        mockProject.current = getMockedProject({
            task: { task_type: 'detection', exclusive_labels: false, labels: [] },
        });

        const { result } = renderHook(() => useProjectLabelsWithEmptyLabel());

        expect(result.current.map(({ name }) => name)).toEqual(['No object']);
    });

    it('does not append an empty label for anomaly detection projects', () => {
        mockProject.current = getMockedProject({
            task: {
                task_type: 'anomaly_detection',
                exclusive_labels: false,
                labels: [
                    { id: 'normal', name: 'Normal', color: '#00FF00', hotkey: null },
                    { id: 'anomaly', name: 'Anomaly', color: '#FF0000', hotkey: null },
                ],
            },
        });

        const { result } = renderHook(() => useProjectLabelsWithEmptyLabel());

        expect(result.current.map(({ name }) => name)).toEqual(['Normal', 'Anomaly']);
    });
});
