import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { setSelectedConfig } from '@/app/consoleState';
import { ToastProvider } from '@/components/Toast/ToastProvider';
import type { Chunk, ConfigListing, KbListing } from '@/lib/api';

import { KbPage } from './KbPage';

const CONFIGS: ConfigListing = {
  default: 'baseline',
  configs: [
    { name: 'baseline', description: 'CPU baseline', scenario: 'collections', loaded: true, stages: {} },
    { name: 'local_best', description: 'Best local stack', scenario: 'collections', loaded: false, stages: {} },
  ],
};

function chunk(id: string, source: string, text: string, score: number | null = null): Chunk {
  return { id, source, text, score };
}

const LATE_FEE_AMOUNT = chunk('late_fees#1', 'kb/late_fees.md', 'Late payment charges > How much the late fee is\n\nThe late fee is 2% of the EMI, capped at 500 rupees.');
const PARTIAL_LATE_FEE = chunk(
  'partial_payments#1',
  'kb/partial_payments.md',
  'Partial payments > Does a partial payment stop the late fee\n\nNo: the late fee still applies to the unpaid part of the EMI.',
);

const LISTING: KbListing = {
  scenario: 'collections',
  chunks: [
    chunk('late_fees#0', 'kb/late_fees.md', 'Late payment charges\n\nA late fee applies when an EMI is missed.'),
    LATE_FEE_AMOUNT,
    chunk('late_fees#2', 'kb/late_fees.md', 'Late payment charges > Can the late fee be waived\n\nA first late fee can be waived once a year.'),
    chunk('partial_payments#0', 'kb/partial_payments.md', 'Partial payments\n\nPart of an EMI can be paid.'),
    PARTIAL_LATE_FEE,
  ],
};

const RESULTS: KbListing = {
  scenario: 'collections',
  chunks: [
    { ...LATE_FEE_AMOUNT, score: 0.812 },
    { ...PARTIAL_LATE_FEE, score: 0.544 },
  ],
};

function jsonResponse(body: unknown, init: ResponseInit = {}): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' }, ...init });
}

function requestUrl(input: RequestInfo | URL): URL {
  const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
  return new URL(raw, 'http://console.test');
}

/** Stubs `fetch` for `/v1/configs` and `/v1/kb`; `kb` decides the listing / search answers. */
function mockApi(kb: (url: URL) => Response = (url) => jsonResponse(url.searchParams.has('q') ? RESULTS : LISTING)) {
  const fetchMock = vi.fn((input: RequestInfo | URL) => {
    const url = requestUrl(input);
    if (url.pathname === '/v1/configs') return Promise.resolve(jsonResponse(CONFIGS));
    if (url.pathname === '/v1/kb') return Promise.resolve(kb(url));
    return Promise.resolve(jsonResponse({ detail: `no route ${url.pathname}` }, { status: 404 }));
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

function kbRequests(fetchMock: ReturnType<typeof mockApi>): URL[] {
  return fetchMock.mock.calls.map(([input]) => requestUrl(input)).filter((url) => url.pathname === '/v1/kb');
}

/** Matches the innermost element whose whole text is `text` (the count line emphasises its
 * numbers in `<strong>`, so a plain string matcher would see the fragments only). */
function withText(text: string) {
  return (_content: string, element: Element | null) =>
    element !== null && element.textContent === text && !Array.from(element.children).some((child) => child.textContent === text);
}

function renderPage() {
  return render(
    <ToastProvider>
      <KbPage />
    </ToastProvider>,
  );
}

describe('KbPage', () => {
  beforeEach(() => {
    setSelectedConfig(null);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('groups the chunks by source document and expands them', async () => {
    const user = userEvent.setup();
    const fetchMock = mockApi();
    renderPage();

    expect(await screen.findByText(withText('5 chunks in 2 documents'))).toBeInTheDocument();
    expect(screen.getByText('scenario collections')).toBeInTheDocument();
    // the server default was adopted as the system
    expect(kbRequests(fetchMock).map((u) => u.search)).toEqual(['?config=baseline']);
    expect(screen.getByRole('combobox', { name: 'System' })).toHaveValue('baseline');

    const lateFees = screen.getByRole('button', { name: /Late payment charges/ });
    const partial = screen.getByRole('button', { name: /^Partial payments/ });
    expect(lateFees).toHaveAttribute('aria-expanded', 'false');
    expect(lateFees).toHaveTextContent('kb/late_fees.md');
    expect(lateFees).toHaveTextContent('How much the late fee is · Can the late fee be waived');
    expect(lateFees).toHaveTextContent('3 chunks');
    expect(partial).toHaveTextContent('2 chunks');
    expect(screen.queryByRole('button', { name: /Copy chunk id/ })).not.toBeInTheDocument();

    await user.click(lateFees);
    expect(lateFees).toHaveAttribute('aria-expanded', 'true');
    const region = screen.getByRole('region', { name: /Late payment charges/ });
    expect(within(region).getAllByRole('button', { name: /Copy chunk id late_fees#/ }).map((b) => b.textContent)).toEqual([
      'late_fees#0',
      'late_fees#1',
      'late_fees#2',
    ]);
    expect(within(region).getByText('Overview')).toBeInTheDocument();
    expect(within(region).getByText('How much the late fee is')).toBeInTheDocument();
    expect(within(region).getByText('The late fee is 2% of the EMI, capped at 500 rupees.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Copy chunk id partial_payments#/ })).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Expand all' }));
    expect(screen.getAllByRole('button', { name: /Copy chunk id/ })).toHaveLength(5);
    expect(screen.getByRole('button', { name: 'Expand all' })).toBeDisabled();

    await user.click(screen.getByRole('button', { name: 'Collapse all' }));
    expect(screen.queryByRole('button', { name: /Copy chunk id/ })).not.toBeInTheDocument();
    expect(lateFees).toHaveAttribute('aria-expanded', 'false');
  });

  it('searches after a debounce and renders the ranked results with scores', async () => {
    const user = userEvent.setup();
    const fetchMock = mockApi();
    renderPage();
    await screen.findByText(withText('5 chunks in 2 documents'));

    await user.type(screen.getByRole('searchbox', { name: 'Search the knowledge base' }), 'late fee');

    expect(await screen.findByText(withText('2 results for “late fee”'))).toBeInTheDocument();
    const searches = kbRequests(fetchMock).filter((u) => u.searchParams.has('q'));
    expect(searches).toHaveLength(1);
    expect(Object.fromEntries(searches[0]?.searchParams ?? [])).toEqual({ config: 'baseline', q: 'late fee', k: '6' });
    // the documents are replaced by the results
    expect(screen.queryByRole('button', { name: /Late payment charges/ })).not.toBeInTheDocument();

    const list = screen.getByRole('list', { name: 'Search results' });
    const [first, second] = within(list).getAllByRole('listitem');
    if (!first || !second) throw new Error('expected two results');
    expect(first).toHaveTextContent(/^Rank 1/);
    expect(within(first).getByRole('button', { name: 'Copy chunk id late_fees#1' })).toBeInTheDocument();
    expect(first).toHaveTextContent('0.812');
    expect(within(second).getByRole('button', { name: 'Copy chunk id partial_payments#1' })).toBeInTheDocument();
    expect(second).toHaveTextContent('0.544');

    // bars are relative to the best score
    const [bestMeter, nextMeter] = within(list).getAllByRole('meter', { name: 'Score' });
    expect(bestMeter).toHaveAttribute('aria-valuenow', '0.812');
    expect(bestMeter).toHaveAttribute('aria-valuemax', '0.812');
    expect(bestMeter?.firstElementChild).toHaveStyle({ width: '100%' });
    expect(nextMeter?.firstElementChild).toHaveStyle({ width: '67%' });

    // the query words are marked in the text
    expect(within(first).getAllByText('late', { selector: 'mark' }).length).toBeGreaterThan(0);
    expect(within(first).getAllByText('fee', { selector: 'mark' }).length).toBeGreaterThan(0);

    // clearing the search brings the documents back without another listing request
    await user.click(screen.getByRole('button', { name: 'Clear search' }));
    expect(screen.getByRole('button', { name: /Late payment charges/ })).toBeInTheDocument();
    expect(screen.getByText(withText('5 chunks in 2 documents'))).toBeInTheDocument();
    expect(kbRequests(fetchMock).filter((u) => !u.searchParams.has('q'))).toHaveLength(1);
  });

  it('shows the error state with a retry, and the empty state for a scenario without documents', async () => {
    const user = userEvent.setup();
    let failures = 1;
    mockApi(() => {
      if (failures > 0) {
        failures -= 1;
        return jsonResponse({ detail: 'kb dir is missing' }, { status: 500 });
      }
      return jsonResponse({ scenario: 'collections', chunks: [] });
    });
    renderPage();

    const title = await screen.findByRole('heading', { name: 'Could not load the knowledge base' });
    const alert = title.closest('[role="alert"]');
    expect(alert).toHaveTextContent('kb dir is missing');

    await user.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByRole('heading', { name: 'No knowledge yet' })).toBeInTheDocument();
    expect(screen.getByText(withText('0 chunks in 0 documents'))).toBeInTheDocument();
  });
});
