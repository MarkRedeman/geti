// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { Label } from '@/api/types';

export const ANOMALY_NORMAL_LABEL_NAME = 'Normal';
export const ANOMALY_ANOMALY_LABEL_NAME = 'Anomaly';

export const ANOMALY_LABEL_NAMES = [ANOMALY_NORMAL_LABEL_NAME, ANOMALY_ANOMALY_LABEL_NAME] as const;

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
