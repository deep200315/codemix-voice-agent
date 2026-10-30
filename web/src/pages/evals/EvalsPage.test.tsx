import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ToastProvider } from '@/components/Toast/ToastProvider';
import type { ResultEntry } from '@/lib/api';

import { ALL_FIXTURES, FIXTURES, UNKNOWN_KIND } from './__fixtures__';
import { EvalsPage } from './EvalsPage';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function mockResults(results: ResultEntry[]) {
  const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ results }));
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

function renderPage() {
  return render(
    <ToastProvider>
      <EvalsPage />
    </ToastProvider>,
  );
}

describe('EvalsPage', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('loads /v1/results and renders every section with its headline', async () => {
    const fetchMock = mockResults(ALL_FIXTURES);
    renderPage();

    expect(screen.getByRole('heading', { level: 1, name: 'Evaluations' })).toBeInTheDocument();
    expect(await screen.findByText('19 results')).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith('/v1/results', expect.objectContaining({ headers: expect.objectContaining({ Accept: 'application/json' }) }));

    const nav = screen.getByRole('navigation', { name: 'Sections' });
    for (const title of ['ASR', 'Retrieval', 'Dialogue LLM', 'Routing', 'Agent evals', 'Latency', 'Drift', 'Shadow', 'Data', 'Training']) {
      expect(within(nav).getByRole('link', { name: new RegExp(`^${title}`) })).toBeInTheDocument();
      expect(screen.getByRole('heading', { level: 2, name: title })).toBeInTheDocument();
    }
    expect(within(nav).getByRole('link', { name: /^Agent evals/ })).toHaveAttribute('href', '#agent');

    expect(screen.getByText(/WER 136% → 45\.3%/)).toBeInTheDocument();
    expect(screen.getByLabelText('local_best: Golden 48%, Red team 66%')).toBeInTheDocument();
    expect(screen.getByLabelText('Learned: Quality vs always-large 122%, Relative cost 41%')).toBeInTheDocument();
    expect(screen.queryByText('Other results')).not.toBeInTheDocument();
  });

  it('keeps every section when kinds are missing and sends unknown kinds to the fallback', async () => {
    mockResults([...FIXTURES.asr, UNKNOWN_KIND]);
    renderPage();

    expect(await screen.findByText('4 results')).toBeInTheDocument();
    expect(screen.getByText(/WER 136% → 45\.3%/)).toBeInTheDocument();
    expect(screen.getByText('No retrieval results yet')).toBeInTheDocument();
    expect(screen.getByText('No agent evals results yet')).toBeInTheDocument();
    expect(screen.getByText(/codemix eval-agent/)).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 2, name: 'Other results' })).toBeInTheDocument();
    expect(screen.getAllByText('mos_listening_sets').length).toBeGreaterThan(0);
    expect(screen.getByText('systems.local_best.mos')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /^Other/ })).toHaveAttribute('href', '#other');
  });

  it('shows an empty state when the server has no results', async () => {
    mockResults([]);
    renderPage();
    expect(await screen.findByText('No evaluations yet')).toBeInTheDocument();
    expect(screen.queryByRole('navigation', { name: 'Sections' })).not.toBeInTheDocument();
  });

  it('reports a failed load and retries', async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn().mockResolvedValueOnce(jsonResponse({ detail: 'results dir unreadable' }, 500)).mockResolvedValueOnce(jsonResponse({ results: FIXTURES.routing }));
    vi.stubGlobal('fetch', fetchMock);
    renderPage();

    expect(await screen.findByRole('heading', { level: 2, name: 'Could not load results' })).toBeInTheDocument();
    expect(screen.getAllByText('results dir unreadable').length).toBeGreaterThan(0);

    await user.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('1 result')).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 2, name: 'Routing' })).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
