import type { RouteObject } from 'react-router-dom';

import { CallDetailPage } from '@/pages/calls/CallDetailPage';
import { CallsPage } from '@/pages/calls/CallsPage';
import { EvalsPage } from '@/pages/evals/EvalsPage';
import { KbPage } from '@/pages/kb/KbPage';
import { LivePage } from '@/pages/live/LivePage';

import { NotFound, RouteError } from './RouteError';
import { Shell } from './Shell';

/** The route table (web/DESIGN.md "Shell"); tests mount it in a `createMemoryRouter`. */
export const routes: RouteObject[] = [
  {
    path: '/',
    element: <Shell />,
    errorElement: <RouteError />,
    children: [
      { index: true, element: <LivePage /> },
      { path: 'calls', element: <CallsPage /> },
      { path: 'calls/:id', element: <CallDetailPage /> },
      { path: 'evals', element: <EvalsPage /> },
      { path: 'kb', element: <KbPage /> },
      { path: '*', element: <NotFound /> },
    ],
  },
];

/** Opt in to the v7 behaviours now so the upgrade is a no-op. */
export const ROUTER_FUTURE = {
  v7_relativeSplatPath: true,
  v7_fetcherPersist: true,
  v7_normalizeFormMethod: true,
  v7_partialHydration: true,
  v7_skipActionErrorRevalidation: true,
} as const;

export const PROVIDER_FUTURE = { v7_startTransition: true } as const;
