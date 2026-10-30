import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

import type { Trace } from '@/lib/api';
import { encodeWav } from '@/lib/audio';

import { CallThread } from './CallThread';
import type { ThreadTurn } from './turn';

const TRACE: Trace = {
  trace_id: 'abc123def4567890',
  total_ms: 1900,
  spans: [
    { stage: 'rag', ms: 20, cold: false, model_version: 'bge-m3', attributes: { chunk_ids: 'faq#1,policy#3', scores: '0.910,0.640' } },
    { stage: 'llm', ms: 1500, cold: true, model_version: 'mlx:qwen2.5-3b', attributes: { schema_valid: true } },
    { stage: 'tts', ms: 380, cold: false, model_version: 'say:geeta', attributes: {} },
  ],
};

const typed: ThreadTurn = {
  id: 't1',
  index: 1,
  at: Date.UTC(2026, 9, 30, 9, 5, 12),
  kind: 'typed',
  text: 'Hello andi, ee nela salary late ayyindi',
  transcript: { text: 'Hello andi, ee nela salary late ayyindi', confidence: 1, audio_ms: 0, lang_tags: ['te-en'] },
  reply: { text: 'Namaste! Nenu artham chesukunnanu.', emotion: 'empathetic', action: 'continue', citations: ['faq#1'] },
  trace: TRACE,
  status: 'done',
};

const spoken: ThreadTurn = {
  id: 't2',
  index: 2,
  at: Date.UTC(2026, 9, 30, 9, 5, 40),
  kind: 'spoken',
  callerAudio: encodeWav(new Int16Array(1600), 16000),
  callerDurationMs: 2100,
  transcript: { text: 'Payment kab tak karna hai?', confidence: 0.86, audio_ms: 2100, lang_tags: ['hi-en'] },
  status: 'thinking',
};

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
}

describe('CallThread', () => {
  beforeAll(() => {
    // jsdom has no object URLs; the players need them for Blob clips.
    const url = URL as unknown as Record<string, unknown>;
    url.createObjectURL = vi.fn(() => 'blob:mock');
    url.revokeObjectURL = vi.fn();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders caller and agent turns with their chips and meta lines', () => {
    const onSelect = vi.fn();
    render(<CallThread turns={[typed, spoken]} selectedId="t1" onSelect={onSelect} config="local_best" />);

    expect(screen.getByRole('log', { name: 'Call transcript' })).toHaveAttribute('aria-live', 'polite');
    expect(screen.getAllByText('You')).toHaveLength(2);
    expect(screen.getAllByText('Priya')).toHaveLength(2);
    expect(screen.getByText('Hello andi, ee nela salary late ayyindi')).toBeInTheDocument();
    expect(screen.getByText('Payment kab tak karna hai?')).toBeInTheDocument();
    expect(screen.getByText('Namaste! Nenu artham chesukunnanu.')).toBeInTheDocument();

    // agent chips: emotion, action, citation; the turn latency
    expect(screen.getByText('Empathetic')).toBeInTheDocument();
    expect(screen.getByText('Continue')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /faq#1/ })).toBeInTheDocument();
    expect(screen.getByText('1.9 s')).toBeInTheDocument();

    // caller meta: typed vs spoken (conf + length), and the recorded clip's player
    expect(screen.getByText('typed')).toBeInTheDocument();
    expect(screen.getByText((_, el) => el?.textContent === 'spoken · conf 0.86 · 2.1 s')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Play your recording' })).toBeInTheDocument();

    // the in-flight turn shows where it is
    expect(screen.getByText('Thinking…')).toBeInTheDocument();

    // selection: aria-current on the selected turn, the #n chip picks another
    const first = screen.getByRole('article', { name: 'Turn 1' });
    expect(first).toHaveAttribute('aria-current', 'true');
    expect(screen.getByRole('article', { name: 'Turn 2' })).not.toHaveAttribute('aria-current');
  });

  it('selects a turn from its chip and opens a citation popover with the chunk text', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ scenario: 'collections', chunks: [{ id: 'faq#1', text: 'Payments made before the 5th carry no late fee.', source: 'faq.md', score: null }] }),
    );
    vi.stubGlobal('fetch', fetchMock);
    const onSelect = vi.fn();
    const user = userEvent.setup();
    render(<CallThread turns={[typed, spoken]} selectedId="t1" onSelect={onSelect} config="local_best" />);

    await user.click(screen.getByRole('button', { name: 'Inspect turn 2' }));
    expect(onSelect).toHaveBeenLastCalledWith('t2');

    await user.click(screen.getByRole('button', { name: /faq#1/ }));
    const dialog = await screen.findByRole('dialog', { name: 'Citation faq#1' });
    expect(await within(dialog).findByText('Payments made before the 5th carry no late fee.')).toBeInTheDocument();
    expect(within(dialog).getByText('faq.md')).toBeInTheDocument();
    expect(fetchMock.mock.calls[0]?.[0]).toBe('/v1/kb?config=local_best&ids=faq%231');
  });

  it('shows an inline error row with a retry for a failed typed turn', async () => {
    const onRetry = vi.fn();
    const user = userEvent.setup();
    const failed: ThreadTurn = { ...typed, id: 't3', index: 3, reply: undefined, trace: undefined, status: 'error', error: { code: 'pipeline_error', message: 'RuntimeError: model missing' } };
    render(<CallThread turns={[failed]} onRetry={onRetry} />);

    expect(screen.getByText('The pipeline failed')).toBeInTheDocument();
    expect(screen.getByText('pipeline_error')).toBeInTheDocument();
    expect(screen.getByText('RuntimeError: model missing')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Retry' }));
    expect(onRetry).toHaveBeenCalledWith(failed);
  });
});
