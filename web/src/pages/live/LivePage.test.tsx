import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

import { setSelectedConfig } from '@/app/consoleState';
import { setVoiceSocket } from '@/app/voiceSocket';
import { ToastProvider } from '@/components/Toast/ToastProvider';
import { VoiceSocket } from '@/lib/socket';

import { LivePage } from './LivePage';

/** A WebSocket double (as in lib/socket.test.ts): records sends, lets the test push frames. */
class FakeWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  static instances: FakeWebSocket[] = [];

  readyState = FakeWebSocket.CONNECTING;
  binaryType = 'blob';
  sent: Array<string | ArrayBuffer | ArrayBufferView> = [];
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;

  constructor(readonly url: string) {
    FakeWebSocket.instances.push(this);
  }

  open() {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.(new Event('open'));
  }

  receive(data: string | ArrayBuffer) {
    this.onmessage?.({ data } as MessageEvent);
  }

  send(data: string | ArrayBuffer | ArrayBufferView) {
    this.sent.push(data);
  }

  close(code?: number, reason?: string) {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.({ code: code ?? 1000, reason: reason ?? '' } as CloseEvent);
  }

  /** The JSON control messages sent so far. */
  get messages(): Array<Record<string, unknown>> {
    return this.sent.filter((s): s is string => typeof s === 'string').map((s) => JSON.parse(s) as Record<string, unknown>);
  }
}

const CONFIGS = {
  default: 'local_best',
  configs: [
    {
      name: 'local_best',
      description: 'The best measured local stack.',
      scenario: 'collections',
      loaded: true,
      stages: { asr: 'mlx_whisper:small-lora', llm: 'mlx:qwen2.5-3b-sft', tts: 'say:geeta' },
    },
    { name: 'baseline', description: '', scenario: 'collections', loaded: false, stages: { asr: 'faster_whisper:small', llm: 'mlx:qwen2.5-3b' } },
  ],
};

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
}

function openSocket(): FakeWebSocket {
  const ws = FakeWebSocket.instances[0];
  if (!ws) throw new Error('the page did not connect');
  act(() => ws.open());
  return ws;
}

async function sendTyped(ws: FakeWebSocket, text: string) {
  const user = userEvent.setup();
  const input = screen.getByRole('textbox', { name: 'Typed caller turn' });
  await user.type(input, `${text}{Enter}`);
  expect(ws.messages).toContainEqual({ type: 'text', text });
  expect(input).toHaveValue('');
}

describe('LivePage', () => {
  beforeAll(() => {
    const url = URL as unknown as Record<string, unknown>;
    url.createObjectURL = vi.fn(() => 'blob:mock');
    url.revokeObjectURL = vi.fn();
  });

  beforeEach(() => {
    setSelectedConfig(null);
    FakeWebSocket.instances = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.startsWith('/v1/configs')) return jsonResponse(CONFIGS);
        if (url.startsWith('/v1/kb')) return jsonResponse({ scenario: 'collections', chunks: [] });
        return new Response(JSON.stringify({ detail: 'not found' }), { status: 404 });
      }),
    );
    setVoiceSocket(new VoiceSocket({ url: 'ws://test/v1/ws', WebSocket: FakeWebSocket as unknown as typeof WebSocket, backoff: { baseMs: 10, maxMs: 20, jitter: 0 } }));
  });

  afterEach(() => {
    setVoiceSocket(null);
    vi.unstubAllGlobals();
  });

  it('starts a call on the default system and sends a typed turn through the socket', async () => {
    render(
      <ToastProvider>
        <LivePage />
      </ToastProvider>,
    );

    // systems load into the picker and the start cards
    expect(await screen.findByRole('button', { name: 'System: local_best' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Start a call' })).toBeInTheDocument();
    expect(screen.getByText('The best measured local stack.')).toBeInTheDocument();

    const ws = openSocket();
    await waitFor(() => expect(ws.messages.length).toBeGreaterThanOrEqual(1));
    const start = ws.messages[0] as { type: string; session_id: string; config: string };
    expect(start).toMatchObject({ type: 'start', config: 'local_best' });
    expect(start.session_id).toMatch(/^[0-9a-f]{32}$/);
    expect(screen.getByRole('button', { name: 'Copy call id' })).toHaveTextContent(start.session_id.slice(0, 12));

    await sendTyped(ws, 'Hello andi');
    expect(screen.getByText('Hello andi')).toBeInTheDocument();
    expect(within(screen.getByRole('list', { name: 'Turn progress' })).getByText('Thinking…')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();

    // the server streams the turn stage by stage: the text first...
    const walk = () => screen.getByRole('list', { name: 'Turn progress' });
    act(() => {
      ws.receive(JSON.stringify({ type: 'transcript', transcript: { text: 'Hello andi', confidence: 1, audio_ms: 0, lang_tags: ['te-en'] } }));
      ws.receive(JSON.stringify({ type: 'reply', reply: { text: 'Namaste! Ela help cheyagalanu?', emotion: 'cheerful', action: 'continue', citations: [] } }));
    });
    expect(screen.getByText('Namaste! Ela help cheyagalanu?')).toBeInTheDocument();
    expect(screen.getByText('Cheerful')).toBeInTheDocument();
    expect(screen.getByText('Synthesizing the voice…')).toBeInTheDocument();
    expect(within(walk()).getByText('Speaking')).toHaveAttribute('aria-current', 'step'); // pending: no frame yet
    expect(screen.queryByRole('button', { name: 'Play the reply' })).not.toBeInTheDocument();
    expect(screen.getByText('Waiting for the trace')).toBeInTheDocument();

    // ...then the voice, a sentence at a time: speaking from the first frame
    act(() => {
      ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 }));
      ws.receive(new Int16Array(2400).buffer);
    });
    expect(within(walk()).getByText('Speaking…')).toHaveAttribute('aria-current', 'step');
    expect(screen.getByRole('group', { name: 'Reply audio, streaming' })).toHaveTextContent('live');
    expect(within(screen.getByRole('article', { name: 'Turn 1' })).getByRole('img', { name: 'Speaking' })).toBeInTheDocument();

    // ...and the whole clip plus the trace close the turn
    act(() => {
      ws.receive(new Int16Array(2400).buffer);
      ws.receive(JSON.stringify({ type: 'audio_end', n_samples: 4800, n_frames: 2 }));
      ws.receive(
        JSON.stringify({
          type: 'latency',
          trace: {
            trace_id: 'abc123',
            total_ms: 1234,
            spans: [
              { stage: 'llm', ms: 934, cold: false, model_version: 'mlx:qwen2.5-3b-sft', attributes: {} },
              { stage: 'tts', ms: 300, cold: false, model_version: 'say:geeta', attributes: { first_audio_ms: 120 } },
            ],
          },
        }),
      );
    });

    expect(screen.getByRole('button', { name: 'Play the reply' })).toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Reply audio, streaming' })).not.toBeInTheDocument();
    expect(screen.getByText('Tenglish')).toBeInTheDocument();
    expect(screen.getByText(/Turn 1 of 1/)).toBeInTheDocument();
    expect(within(screen.getByRole('list', { name: 'Stage spans' })).getAllByRole('listitem')).toHaveLength(2);
    expect(screen.getByText('first audio at 120 ms')).toBeInTheDocument();
    expect(screen.getByText(/Ready · last turn/)).toBeInTheDocument();
    expect(within(screen.getByRole('article', { name: 'Turn 1' })).getByText('1.2 s')).toBeInTheDocument();
  });

  it('fails the in-flight turn on a server error, retries it, and New call starts a fresh session', async () => {
    const user = userEvent.setup();
    render(
      <ToastProvider>
        <LivePage />
      </ToastProvider>,
    );
    await screen.findByRole('button', { name: 'System: local_best' });
    const ws = openSocket();
    await waitFor(() => expect(ws.messages.length).toBeGreaterThanOrEqual(1));
    const first = ws.messages[0] as { session_id: string };

    await sendTyped(ws, 'EMI late ho gayi');
    act(() => {
      ws.receive(JSON.stringify({ type: 'error', code: 'pipeline_error', message: 'RuntimeError: adapter missing' }));
    });
    // inline row in the thread plus a toast
    expect(screen.getAllByText('The pipeline failed').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('pipeline_error')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled(); // nothing typed

    await user.click(screen.getByRole('button', { name: 'Retry' }));
    expect(ws.messages.filter((m) => m.type === 'text')).toHaveLength(2);

    await user.click(screen.getByRole('button', { name: 'New call' }));
    expect(screen.getByRole('heading', { name: 'Start a call' })).toBeInTheDocument();
    const starts = ws.messages.filter((m) => m.type === 'start') as Array<{ session_id: string }>;
    expect(starts).toHaveLength(2);
    expect(starts[1]?.session_id).toMatch(/^[0-9a-f]{32}$/);
    expect(starts[1]?.session_id).not.toBe(first.session_id);
  });
});
