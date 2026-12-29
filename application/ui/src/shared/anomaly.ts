// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { Label } from '@/api/types';

export const ANOMALY_NORMAL_LABEL_NAME = 'Normal';
export const ANOMALY_ANOMALY_LABEL_NAME = 'Anomaly';

export const ANOMALY_LABEL_NAMES = [ANOMALY_NORMAL_LABEL_NAME, ANOMALY_ANOMALY_LABEL_NAME] as const;

export const ANOMALY_NORMAL_LABEL_NAMES = ['normal', 'good', 'background', 'ok', 'healthy'] as const;
export const ANOMALY_ANOMALY_LABEL_NAMES = ['anomaly', 'anomalous', 'defect', 'bad', 'abnormal'] as const;

export const isNormalLabelName = (name: string): boolean =>
    ANOMALY_NORMAL_LABEL_NAMES.includes(name.trim().toLowerCase() as (typeof ANOMALY_NORMAL_LABEL_NAMES)[number]);

export const isAnomalyLabelName = (name: string): boolean =>
    ANOMALY_ANOMALY_LABEL_NAMES.includes(name.trim().toLowerCase() as (typeof ANOMALY_ANOMALY_LABEL_NAMES)[number]);

export const resolveAnomalyLabelNames = (datasetLabels: string[]): [string, string] => {
    const normalLabel = datasetLabels.find(isNormalLabelName);
    const anomalyLabel = datasetLabels.find(isAnomalyLabelName);
    return [normalLabel ?? ANOMALY_NORMAL_LABEL_NAME, anomalyLabel ?? ANOMALY_ANOMALY_LABEL_NAME];
};

export const isAnomalyCompatibleLabels = (names: string[]): boolean =>
    names.length === 2 && isNormalLabelName(names[0]) && isAnomalyLabelName(names[1]);

export const createDefaultAnomalyLabels = (): Label[] => [
    {
        id: crypto.randomUUID(),
        name: ANOMALY_NORMAL_LABEL_NAME,
        color: '#25A18E',
        hotkey: null,
    },
    {
        id: crypto.randomUUID(),
        name: ANOMALY_ANOMALY_LABEL_NAME,
        color: '#E96115',
        hotkey: null,
    },
];
