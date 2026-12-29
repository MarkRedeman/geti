// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { AnnotationType, TaskType } from '@/api/types';

import { isAnomalyCompatibleLabels } from '../../../../../shared/anomaly';

export const TASK_SELECTION_FORM_ID = 'task-selection-form';

export const getAllowedTaskTypes = (
    annotationType: AnnotationType | undefined,
    isGetiFormat = false,
    labels: string[] = []
): TaskType[] => {
    const canUseAnomalyDetection = isGetiFormat && isAnomalyCompatibleLabels(labels);

    if (annotationType === 'label') {
        return canUseAnomalyDetection ? ['classification', 'anomaly_detection'] : ['classification'];
    }

    return canUseAnomalyDetection
        ? ['classification', 'detection', 'instance_segmentation', 'anomaly_detection']
        : ['classification', 'detection', 'instance_segmentation'];
};

export const getRecommendedTaskType = (annotationType: AnnotationType | undefined): TaskType | undefined => {
    switch (annotationType) {
        case 'bounding_box':
            return 'detection';
        case 'polygon':
            return 'instance_segmentation';
        case 'label':
            return 'classification';
        case 'unknown':
        case undefined:
            return undefined;
    }
};
