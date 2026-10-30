import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ToastProvider } from '@/components';
import type { CallDetail, TrafficRecord } from '@/lib/api';
import { formatDateTime } from '@/lib/format';

import { CallDetailPage } from './CallDetailPage';

const SESSION = '3f9a1c2e5b7d4a6f8c0e1d2b3a4c5d6e';

function record(overrides: Partial<TrafficRecord> = {}): TrafficRecord {
  return {
    session_id: SESSION,
    ts: '2026-10-30T08:35:00Z',
    config_name: 'local_best',
    config_version: 'a1b2c3d4e5f6',
    trace_id: 'tr-1',
    lang: 'hi-en',
    transcript: { text: 'Hello andi, ee nela salary late ayyindi', confidence: 0.86, audio_ms: 2100, lang_tags: ['hi-en'] },
    reply: { text: 'Samajh gayi. Main check karti hoon.', emotion: 'empathetic', action: 'continue', citations: ['policy.md#1'] },
    stage_ms: { asr: 240, llm: 610, tts: 280 },
    cold: false,
    route: 'small',
    flags: { low_confidence: false, guard_triggered: false, handoff: false },
    audio_ref: `audio/${SESSION}/tr-1-caller.wav`,
    reply_audio_ref: `audio/${SESSION}/tr-1-agent.wav`,
    trace: {
      trace_id: 'tr-1',
      total_ms: 1130,
      spans: [
        { stage: 'asr', ms: 240, cold: false, model_version: 'mlx_whisper:small', attributes: {} },
        { stage: 'rag', ms: 18, cold: false, model_version: 'bge-m3', attributes: { chunk_ids: 'policy.md#1,faq.md#3', scores: '0.91,0.72' } },
        { stage: 'route', ms: 2, cold: false, model_version: null, attributes: { route: 'small', reason: 'confident, in scope', intent: 'payment_delay' } },
        { stage: 'llm', ms: 610, cold: false, model_version: 'qwen:1.5b', attributes: { schema_valid: true } },
        { stage: 'tts', ms: 280, cold: false, model_version: 'kokoro:v1', attributes: {} },
      ],
    },
    ...overrides,
  };
}

const DETAIL: CallDetail = {
  session_id: SESSION,
  turns: [
    record(),
    record({
      ts: '2026-10-30T08:36:30Z',
      trace_id: 'tr-2',
      transcript: { text: 'Mera EMI kab due hai?', confidence: 1, audio_ms: 0, lang_tags: ['hi-en'] },
      audio_ref: null,
      route: 'large',
      cold: true,
      reply: { text: 'Aapka EMI 5 November ko due hai.', emotion: 'neutral', action: 'continue', citations: [] },
      trace: null,
      stage_ms: { llm: 1800 },
    }),
    record({
      ts: '2026-10-30T08:37:12Z',
      trace_id: 'tr-3',
      transcript: null,
      lang: 'te-en',
      route: 'human',
      flags: { low_confidence: false, guard_triggered: false, handoff: true },
      reply: { text: 'Main aapko agent se connect karti hoon.', emotion: 'apologetic', action: 'escalate_human', citations: [] },
      audio_ref: null,
      trace: null,
      stage_ms: { tts: 70 },
    }),
  ],
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function stubFetch(answer: (url: string) => Response = () => json(DETAIL)) {
  const fetchMock = vi.fn((input: RequestInfo | URL) => {
    const url = String(input);
    if (url.startsWith(`/v1/calls/${SESSION}`) && !url.includes('/audio/')) return Promise.resolve(answer(url));
    return Promise.resolve(json({ detail: 'not found' }, 404));
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

function LocationProbe() {
  const location = useLocation();
  return <output data-testid="location">{location.pathname}</output>;
}

function renderPage(id = SESSION) {
  render(
    <ToastProvider>
      <MemoryRouter initialEntries={[`/calls/${id}`]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Routes>
          <Route path="/calls/:id" element={<CallDetailPage />} />
          <Route path="/calls" element={<h1>Calls</h1>} />
        </Routes>
        <LocationProbe />
      </MemoryRouter>
    </ToastProvider>,
  );
}

describe('CallDetailPage', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('shows the call header, the facts and every turn of the thread', async () => {
    const fetchMock = stubFetch();
    renderPage();

    expect(screen.getByRole('heading', { level: 1, name: 'Call' })).toBeInTheDocument();
    const log = await screen.findByRole('log', { name: 'Call transcript' });
    expect(fetchMock.mock.calls.map((c) => String(c[0]))).toContain(`/v1/calls/${SESSION}`);

    // header: id chip (copy), system, language, one-line summary
    expect(screen.getByRole('button', { name: `Copy call id ${SESSION}` })).toHaveTextContent('3f9a1c2e5b7d');
    expect(screen.getByText('local_best')).toBeInTheDocument();
    expect(screen.getByText('Tenglish')).toBeInTheDocument();
    expect(screen.getByText(`3 turns · ${formatDateTime('2026-10-30T08:35:00Z')} · 2 min 12 s`)).toBeInTheDocument();

    // facts
    const facts = screen.getByRole('region', { name: 'Call summary' });
    expect(within(facts).getByText('3.0 s')).toBeInTheDocument();
    expect(within(facts).getByText('1.0 s / turn · max 1.8 s · budget 1.5 s')).toBeInTheDocument();
    expect(within(facts).getByText('1 spoken · 1 typed · 1 no speech')).toBeInTheDocument();
    expect(within(facts).getByText('Small model')).toBeInTheDocument();
    expect(within(facts).getByText('Large model')).toBeInTheDocument();
    expect(within(facts).getByText('Human handoff')).toBeInTheDocument();
    expect(within(facts).getByText('Handoff')).toBeInTheDocument();
    expect(within(facts).getByText('a1b2c3d4e5f6')).toBeInTheDocument();
    expect(within(facts).getByText('1 turn paid cold-start costs')).toBeInTheDocument();

    // thread: three turns in log order, mapped from the records
    const turns = within(log).getAllByRole('article');
    expect(turns.map((t) => t.getAttribute('aria-label'))).toEqual(['Turn 1', 'Turn 2', 'Turn 3']);
    expect(within(log).getByText('Hello andi, ee nela salary late ayyindi')).toBeInTheDocument();
    expect(within(log).getByText('Mera EMI kab due hai?')).toBeInTheDocument();
    expect(within(log).getByText('Samajh gayi. Main check karti hoon.')).toBeInTheDocument();
    expect(within(log).getByText('No speech was detected in the recording.')).toBeInTheDocument();
    expect(within(log).getByRole('button', { name: 'Play your recording' })).toBeInTheDocument(); // the kept caller clip
    expect(within(log).getAllByRole('button', { name: 'Play the reply' })).toHaveLength(3);
  });

  it('inspects the newest turn by default and the one picked in the thread', async () => {
    stubFetch();
    renderPage();
    const user = userEvent.setup();
    const log = await screen.findByRole('log', { name: 'Call transcript' });

    expect(within(log).getByRole('article', { name: 'Turn 3' })).toHaveAttribute('aria-current', 'true');
    expect(screen.getByRole('complementary', { name: 'Turn 3 inspector' })).toBeInTheDocument();

    await user.click(within(log).getByRole('button', { name: 'Inspect turn 1' }));
    expect(within(log).getByRole('article', { name: 'Turn 1' })).toHaveAttribute('aria-current', 'true');
    expect(within(log).getByRole('article', { name: 'Turn 3' })).not.toHaveAttribute('aria-current');
    expect(screen.getByRole('complementary', { name: 'Turn 1 inspector' })).toBeInTheDocument();
  });

  it('tells an unknown id apart from a failure', async () => {
    stubFetch(() => json({ detail: 'unknown call' }, 404));
    renderPage();
    expect(await screen.findByRole('heading', { name: 'No such call' })).toBeInTheDocument();
    expect(screen.getByText('This id is not in the turn log.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Back to calls' })).toBeInTheDocument();
    vi.unstubAllGlobals();
  });

  it('shows a danger state with a retry when the server fails', async () => {
    stubFetch(() => json({ detail: 'log unreadable' }, 500));
    renderPage();
    expect(await screen.findByRole('heading', { name: 'Could not load the call' })).toBeInTheDocument();
    expect(screen.getByText('The server answered 500: log unreadable')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument();
  });

  it('goes back to the list from the empty states', async () => {
    stubFetch(() => json({ detail: 'unknown call' }, 404));
    renderPage();
    const user = userEvent.setup();
    await user.click(await screen.findByRole('button', { name: 'Back to calls' }));
    expect(screen.getByTestId('location')).toHaveTextContent('/calls');
  });
});
