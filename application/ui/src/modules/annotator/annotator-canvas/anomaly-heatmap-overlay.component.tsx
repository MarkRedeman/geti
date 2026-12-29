// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

type AnomalyHeatmapOverlayProps = {
    src: string;
    width: number;
    height: number;
};

export const AnomalyHeatmapOverlay = ({ src, width, height }: AnomalyHeatmapOverlayProps) => {
    return (
        <div
            data-testid={'anomaly-heatmap-overlay'}
            style={{
                position: 'absolute',
                inset: 0,
                width,
                height,
                pointerEvents: 'none',
                zIndex: 1,
            }}
        >
            <img
                src={src}
                width={width}
                height={height}
                alt={'Anomaly heatmap'}
                aria-label={'Anomaly heatmap'}
                style={{
                    width: '100%',
                    height: '100%',
                    objectFit: 'fill',
                    pointerEvents: 'none',
                    userSelect: 'none',
                }}
            />
        </div>
    );
};
