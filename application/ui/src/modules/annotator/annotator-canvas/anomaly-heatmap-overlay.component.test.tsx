// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { screen } from '@testing-library/react';
import { render } from 'test-utils/render';

import { AnomalyHeatmapOverlay } from './anomaly-heatmap-overlay.component';

describe('AnomalyHeatmapOverlay', () => {
    it('renders the heatmap image sized to the media', () => {
        render(<AnomalyHeatmapOverlay src='data:image/png;base64,abc' width={320} height={240} />);

        expect(screen.getByTestId('anomaly-heatmap-overlay')).toBeInTheDocument();
        const image = screen.getByRole('img', { name: 'Anomaly heatmap' });
        expect(image).toHaveAttribute('src', 'data:image/png;base64,abc');
        expect(image).toHaveAttribute('width', '320');
        expect(image).toHaveAttribute('height', '240');
    });
});
