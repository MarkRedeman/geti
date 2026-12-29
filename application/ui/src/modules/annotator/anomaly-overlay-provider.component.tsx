// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { createContext, ReactNode, use } from 'react';

const AnomalyOverlayContext = createContext<string | null>(null);

type AnomalyOverlayProviderProps = {
    overlay: string | null;
    children: ReactNode;
};

export const AnomalyOverlayProvider = ({ overlay, children }: AnomalyOverlayProviderProps) => {
    return <AnomalyOverlayContext value={overlay}>{children}</AnomalyOverlayContext>;
};

export const useAnomalyOverlay = (): string | null => {
    return use(AnomalyOverlayContext);
};
