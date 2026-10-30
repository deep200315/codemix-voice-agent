import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ToastProvider } from '@/components';
import type { CallSummary, ConfigListing } from '@/lib/api';

import { CallsPage } from './CallsPage';

const CONFIGS: ConfigListing = {
  default: 'local_best',
  configs: [
    { name: 'baseline', description: 'Cloud ASR, small LLM', scenario: 'collections', loaded: false, stages: {} },
    { name: 'local_best', description: 'Everything on the Mac', scenario: 'collections', loaded: true, stages: {} },
  ],
};

const CALLS: CallSummary[] = [
  {
    session_id: '3f9a1c2e5b7d4a6f8c0e1d2b3a4c5d6e',
    config_name: 'local_best',
    started_at: '2026-10-30T08:35:00Z',
    last_at: '2026-10-30T08:37:12Z',
    turns: 3,
    lang: 'hi-en',
    total_ms: 3000,
    routes: { small: 2, human: 1 },
    flags: { low_confidence: 2, guard_triggered: 0, handoff: 1 },
    first_caller_text: 'Hello andi, ee nela salary late ayyindi',
  },
  {
    session_id: 'bbbb1c2e5b7d4a6f8c0e1d2b3a4c5d6e',
    config_name: 'baseline',
    started_at: '2026-10-29T18:02:00Z',
    last_at: '2026-10-29T18:02:40Z',
    turns: 1,
    lang: 'te-en',
    total_ms: 900,
    routes: { small: 1 },
    flags: { low_confidence: 0, guard_triggered: 0, handoff: 0 },
    first_caller_text: 'Refund status cheppandi',
  },
];

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

/** A fetch that answers the two routes the page uses; `calls` can be a function of the URL. */
function stubFetch(calls: CallSummary[] | ((url: string) => Response) = CALLS) {
  const fetchMock = vi.fn((input: RequestInfo | URL) => {
    const url = String(input);
    if (url.startsWith('/v1/configs')) return Promise.resolve(json(CONFIGS));
    if (url.startsWith('/v1/calls')) return Promise.resolve(typeof calls === 'function' ? calls(url) : json({ calls }));
    return Promise.resolve(json({ detail: 'not found' }, 404));
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

/** Where the router is now, for assertions on navigation and the URL-kept filters. */
function LocationProbe() {
  const location = useLocation();
  return <output data-testid="location">{`${location.pathname}${location.search}`}</output>;
}

function renderPage(initialEntry = '/calls') {
  render(
    <ToastProvider>
      <MemoryRouter initialEntries={[initialEntry]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Routes>
          <Route path="/calls" element={<CallsPage />} />
          <Route path="/calls/:id" element={<h1>Detail</h1>} />
          <Route path="/" element={<h1>Live</h1>} />
        </Routes>
        <LocationProbe />
      </MemoryRouter>
    </ToastProvider>,
  );
  return { location: () => screen.getByTestId('location').textContent };
}

describe('CallsPage', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders a row per call with caller text, system, counts, latency and flags', async () => {
    const fetchMock = stubFetch();
    renderPage();

    expect(screen.getByRole('heading', { level: 1, name: 'Calls' })).toBeInTheDocument();
    const first = (await screen.findByText('Hello andi, ee nela salary late ayyindi')).closest('tr');
    expect(first).not.toBeNull();
    const row = within(first as HTMLTableRowElement);
    expect(row.getByText('local_best')).toBeInTheDocument();
    expect(row.getByText('Hinglish')).toBeInTheDocument();
    expect(row.getByText('3')).toBeInTheDocument();
    expect(row.getByText('3.0 s')).toBeInTheDocument();
    expect(row.getByText('1.0 s / turn')).toBeInTheDocument();
    expect(row.getByText(/3f9a1c2e/)).toHaveTextContent('3f9a1c2e · 2 small · 1 human');
    const flags = row.getByRole('list', { name: 'Flags' });
    expect(within(flags).getByText('Low confidence')).toBeInTheDocument();
    expect(within(flags).getByText('×2')).toBeInTheDocument();
    expect(within(flags).getByText('Handoff')).toBeInTheDocument();
    expect(within(flags).queryByText('Guard')).not.toBeInTheDocument();

    expect(screen.getAllByRole('row')).toHaveLength(3); // header + 2 calls
    expect(screen.getByText('2 calls, newest first')).toBeInTheDocument();
    expect(fetchMock.mock.calls.map((c) => String(c[0]))).toContain('/v1/calls?limit=100');
  });

  it('filters by text on the client and by system on the server, both kept in the URL', async () => {
    const fetchMock = stubFetch();
    const { location } = renderPage();
    const user = userEvent.setup();
    await screen.findByText('Refund status cheppandi');

    await user.type(screen.getByRole('searchbox', { name: 'Filter calls' }), 'salary');
    expect(screen.queryByText('Refund status cheppandi')).not.toBeInTheDocument();
    expect(screen.getByText('Hello andi, ee nela salary late ayyindi')).toBeInTheDocument();
    expect(location()).toBe('/calls?q=salary');
    expect(screen.getByText('1 of 2 calls match')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Clear search' }));
    expect(location()).toBe('/calls');
    expect(screen.getByText('Refund status cheppandi')).toBeInTheDocument();

    const select = screen.getByRole('combobox', { name: 'System' });
    expect(within(select).getAllByRole('option').map((o) => o.textContent)).toEqual(['All systems', 'baseline', 'local_best']);
    await user.selectOptions(select, 'baseline');
    await waitFor(() => expect(fetchMock.mock.calls.map((c) => String(c[0]))).toContain('/v1/calls?limit=100&config=baseline'));
    expect(location()).toBe('/calls?config=baseline');
  });

  it('opens the detail when a row is activated with the keyboard', async () => {
    stubFetch();
    const { location } = renderPage();
    const user = userEvent.setup();
    const cell = await screen.findByText('Refund status cheppandi');

    (cell.closest('tr') as HTMLTableRowElement).focus();
    await user.keyboard('{Enter}');
    expect(location()).toBe('/calls/bbbb1c2e5b7d4a6f8c0e1d2b3a4c5d6e');
  });

  it('shows the empty state when the log is empty', async () => {
    stubFetch([]);
    renderPage();

    expect(await screen.findByRole('heading', { name: 'No calls yet' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Start a call' })).toBeInTheDocument();
  });

  it('shows a danger state with the server detail when the request fails', async () => {
    stubFetch(() => json({ detail: 'log unreadable' }, 500));
    renderPage();

    expect(await screen.findByRole('heading', { name: 'Could not load calls' })).toBeInTheDocument();
    expect(screen.getByText('The server answered 500: log unreadable')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument();
  });

  it('reads the filters from the URL and offers to clear them when nothing matches', async () => {
    stubFetch();
    const { location } = renderPage('/calls?q=nothing-like-this&config=local_best');
    const user = userEvent.setup();

    expect(await screen.findByRole('heading', { name: 'No matching calls' })).toBeInTheDocument();
    expect(screen.getByRole('searchbox', { name: 'Filter calls' })).toHaveValue('nothing-like-this');
    expect(screen.getByRole('combobox', { name: 'System' })).toHaveValue('local_best');

    await user.click(screen.getByRole('button', { name: 'Clear filters' }));
    expect(location()).toBe('/calls');
  });
});
