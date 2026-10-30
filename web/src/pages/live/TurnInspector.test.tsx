import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type { Trace } from '@/lib/api';

import type { ThreadTurn } from './turn';
import { TurnInspector } from './TurnInspector';

// A guarded turn: the LLM and guard stages ran twice (the first reply was regenerated).
const TRACE: Trace = {
  trace_id: 'deadbeef00112233',
  total_ms: 1812,
  spans: [
    { stage: 'vad', ms: 12, cold: false, model_version: 'silero', attributes: {} },
    { stage: 'asr', ms: 410, cold: true, model_version: 'mlx_whisper:small-lora', attributes: { confidence: 0.86 } },
    { stage: 'lid', ms: 1, cold: false, model_version: 'heuristic', attributes: { lang: 'hi-en' } },
    { stage: 'rag', ms: 25, cold: false, model_version: 'bge-m3', attributes: { chunk_ids: 'faq#1,policy#3', scores: '0.910,0.640', n_chunks: 2 } },
    { stage: 'route', ms: 2, cold: false, model_version: 'rules', attributes: { route: 'large', reason: 'low ASR confidence', router: 'rules', intent: 'payment_delay', sentiment: -0.4 } },
    { stage: 'llm', ms: 900, cold: false, model_version: 'mlx:qwen2.5-7b', attributes: { model: 'large', cascaded: false, schema_valid: true } },
    { stage: 'guard', ms: 3, cold: false, model_version: 'guard-v1', attributes: { n_violations: 1, violations: 'off_policy_promise' } },
    { stage: 'llm', ms: 450, cold: false, model_version: 'mlx:qwen2.5-7b', attributes: { model: 'large', regenerated: true, schema_valid: true } },
    { stage: 'guard', ms: 2, cold: false, model_version: 'guard-v1', attributes: { n_violations: 0, violations: '' } },
    { stage: 'tts', ms: 7, cold: false, model_version: 'say:geeta', attributes: {} },
  ],
};

const turn: ThreadTurn = {
  id: 't3',
  index: 3,
  at: Date.UTC(2026, 9, 30, 9, 6, 0),
  kind: 'spoken',
  transcript: { text: 'EMI late ho gayi', confidence: 0.86, audio_ms: 1800, lang_tags: ['hi-en'] },
  reply: { text: 'Samajh gayi.', emotion: 'empathetic', action: 'continue', citations: ['faq#1'] },
  trace: TRACE,
  status: 'done',
};

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
}

describe('TurnInspector', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders the timeline with one bar per span, the total against the budget and cold stages', () => {
    render(<TurnInspector turn={turn} turnCount={5} />);

    expect(screen.getByText(/Turn 3 of 5/)).toBeInTheDocument();
    expect(screen.getByText('Large model')).toBeInTheDocument();
    const rows = within(screen.getByRole('list', { name: 'Stage spans' })).getAllByRole('listitem');
    expect(rows).toHaveLength(TRACE.spans.length);
    expect(rows[1]).toHaveTextContent('ASR');
    expect(rows[1]).toHaveTextContent('410 ms');
    expect(rows[1]).toHaveTextContent('cold');
    expect(rows[5]).toHaveTextContent('LLM1st');
    expect(rows[7]).toHaveTextContent('LLM2nd');
    expect(screen.getByText('1.8 s')).toBeInTheDocument();
    expect(screen.getByText('/ 1,480 ms budget')).toBeInTheDocument();
    expect(screen.getByText('1 cold stage · 10 spans')).toBeInTheDocument();
  });

  it('marks when the first audio frame left a streamed TTS stage', () => {
    const streamed: Trace = {
      trace_id: 'feedface00000000',
      total_ms: 33400,
      spans: [
        { stage: 'asr', ms: 2000, cold: false, model_version: 'mlx_whisper:small-lora', attributes: {} },
        { stage: 'llm', ms: 600, cold: false, model_version: 'mlx:qwen2.5-3b-sft', attributes: { schema_valid: true } },
        { stage: 'tts', ms: 30800, cold: false, model_version: 'parler:indic', attributes: { first_audio_ms: 4100 } },
      ],
    };
    const { rerender } = render(<TurnInspector turn={{ ...turn, trace: streamed }} />);

    expect(screen.getByText('first audio at 4.1 s')).toBeInTheDocument();
    expect(screen.getByText(/6\.7 s into the turn/)).toBeInTheDocument();
    const rows = within(screen.getByRole('list', { name: 'Stage spans' })).getAllByRole('listitem');
    expect(rows).toHaveLength(3);
    expect(rows[2]).toHaveAttribute('title', expect.stringContaining('first audio at 4.1 s'));
    expect(rows[2]?.querySelector('.firstAudioTick')).toHaveStyle({ left: `${((4100 / 30800) * 100).toFixed(2)}%` });
    expect(rows[1]?.querySelector('.firstAudioTick')).toBeNull();
    expect(screen.getByText(/the accent tick on TTS its first audio frame/)).toBeInTheDocument();

    // a trace without the attribute (the server did not stream) shows no mark
    rerender(<TurnInspector turn={turn} />);
    expect(screen.queryByText(/first audio at/)).not.toBeInTheDocument();
    expect(document.querySelector('.firstAudioTick')).toBeNull();
  });

  it('lists retrieved chunks with scores, marks the cited one and loads the text', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        jsonResponse({
          scenario: 'collections',
          chunks: [
            { id: 'faq#1', text: 'Payments made before the 5th carry no late fee.', source: 'faq.md', score: null },
            { id: 'policy#3', text: 'A callback can be scheduled within two working days.', source: 'policy.md', score: null },
          ],
        }),
      ),
    );
    const user = userEvent.setup();
    render(<TurnInspector turn={turn} config="local_best" />);

    await user.click(screen.getByRole('tab', { name: /Retrieval/ }));
    const list = screen.getByRole('list', { name: 'Retrieved chunks' });
    const chunks = within(list).getAllByRole('listitem');
    expect(chunks).toHaveLength(2);
    expect(chunks[0]).toHaveTextContent('faq#1');
    expect(chunks[0]).toHaveTextContent('0.910');
    expect(chunks[0]).toHaveTextContent('cited');
    expect(chunks[1]).toHaveTextContent('policy#3');
    expect(chunks[1]).toHaveTextContent('0.640');
    expect(chunks[1]).not.toHaveTextContent('cited');
    expect(await within(list).findByText('A callback can be scheduled within two working days.')).toBeInTheDocument();

    await user.click(within(list).getByRole('button', { name: 'Expand chunk policy#3' }));
    expect(within(list).getByRole('button', { name: 'Collapse chunk policy#3' })).toHaveAttribute('aria-expanded', 'true');
  });

  it('shows the routing decision, guard passes, schema and model versions', async () => {
    const user = userEvent.setup();
    render(<TurnInspector turn={turn} />);

    await user.click(screen.getByRole('tab', { name: 'Routing' }));
    expect(screen.getByText('low ASR confidence')).toBeInTheDocument();
    expect(screen.getByText('payment_delay')).toBeInTheDocument();
    expect(screen.getByText('-0.40')).toBeInTheDocument();
    expect(screen.getByText('off_policy_promise')).toBeInTheDocument();
    expect(screen.getByText('clean')).toBeInTheDocument();
    expect(screen.getAllByText('valid')).toHaveLength(2);
    expect(screen.getByText('answered by the large model')).toBeInTheDocument();
    expect(screen.getByText('mlx_whisper:small-lora')).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Raw' }));
    expect(screen.getByText(/"trace_id": "deadbeef00112233"/)).toBeInTheDocument();
  });

  it('has empty states for no turn, a turn still in flight and a failed turn', () => {
    const { rerender } = render(<TurnInspector turn={null} />);
    expect(screen.getByText('No turn yet')).toBeInTheDocument();

    rerender(<TurnInspector turn={{ ...turn, trace: undefined, status: 'thinking' }} />);
    expect(screen.getByText('Waiting for the trace')).toBeInTheDocument();

    rerender(<TurnInspector turn={{ ...turn, trace: undefined, status: 'error', error: { code: 'no_audio', message: 'end_of_utterance with no audio' } }} />);
    expect(screen.getByText('No audio reached the server')).toBeInTheDocument();
  });
});
