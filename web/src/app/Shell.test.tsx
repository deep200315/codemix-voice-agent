import { render, screen } from '@testing-library/react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ToastProvider } from '@/components/Toast/ToastProvider';

import { PROVIDER_FUTURE, ROUTER_FUTURE, routes } from './routes';

describe('Shell', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders the nav, the status pill and the current page', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify({ status: 'ok' }), { status: 200, headers: { 'Content-Type': 'application/json' } }))),
    );
    const router = createMemoryRouter(routes, { initialEntries: ['/calls'], future: ROUTER_FUTURE });
    render(
      <ToastProvider>
        <RouterProvider router={router} future={PROVIDER_FUTURE} />
      </ToastProvider>,
    );

    const nav = screen.getByRole('navigation', { name: 'Primary' });
    for (const label of ['Live call', 'Calls', 'Evaluations', 'Knowledge']) {
      expect(nav).toContainElement(screen.getByRole('link', { name: label }));
    }
    expect(screen.getByRole('link', { name: 'Calls' })).toHaveAttribute('aria-current', 'page');
    expect(screen.getByRole('heading', { level: 1, name: 'Calls' })).toBeInTheDocument();
    expect(await screen.findByText('Connected')).toBeInTheDocument();
  });
});
