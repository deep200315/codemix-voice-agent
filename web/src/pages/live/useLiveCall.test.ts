import { act, renderHook } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { VoiceSocket } from '@/lib/socket';

import { useLiveCall } from './useLiveCall';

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

  get messages(): Array<Record<string, unknown>> {
    return this.sent.filter((s): s is string => typeof s === 'string').map((s) => JSON.parse(s) as Record<string, unknown>);
  }
}

const REPLY = { text: 'Namaste. Nenu help chestanu.', emotion: 'neutral', action: 'continue', citations: [] };
const TRACE = {
  trace_id: 'abc123',
  total_ms: 33400,
  spans: [
    { stage: 'llm', ms: 2600, cold: false, model_version: 'mlx:qwen2.5-3b', attributes: {} },
    { stage: 'tts', ms: 30800, cold: false, model_version: 'parler', attributes: { first_audio_ms: 4100 } },
  ],
};

function setup() {
  FakeWebSocket.instances = [];
  const socket = new VoiceSocket({ url: 'ws://test/v1/ws', WebSocket: FakeWebSocket as unknown as typeof WebSocket, backoff: { baseMs: 10, maxMs: 20, jitter: 0 } });
  const hook = renderHook(() => useLiveCall(socket, 'local_best'));
  const ws = FakeWebSocket.instances[0];
  if (!ws) throw new Error('the hook did not connect');
  act(() => ws.open());
  return { ...hook, ws };
}

describe('useLiveCall', () => {
  it('walks a typed turn thinking -> synthesizing (reply) -> speaking (first frame) -> done (latency)', () => {
    const { result, ws, unmount } = setup();
    expect(ws.messages[0]).toMatchObject({ type: 'start', config: 'local_best' });

    act(() => {
      expect(result.current.sendText('  Hello andi ')).toBe(true);
    });
    expect(ws.messages[1]).toEqual({ type: 'text', text: 'Hello andi' });
    const turn = () => result.current.turns[0];
    expect(turn()).toMatchObject({ kind: 'typed', text: 'Hello andi', status: 'thinking', index: 1 });
    expect(result.current.pendingTurn?.id).toBe(turn()?.id);

    act(() => ws.receive(JSON.stringify({ type: 'transcript', transcript: { text: 'Hello andi', confidence: 1, audio_ms: 0, lang_tags: ['te-en'] } })));
    expect(turn()?.status).toBe('thinking');
    expect(turn()?.transcript?.lang_tags).toEqual(['te-en']);

    // the reply text is in before any audio exists
    act(() => ws.receive(JSON.stringify({ type: 'reply', reply: REPLY })));
    expect(turn()?.status).toBe('synthesizing');
    expect(turn()?.reply).toEqual(REPLY);
    expect(turn()?.replyAudio).toBeUndefined();
    expect(result.current.pendingTurn?.id).toBe(turn()?.id);

    // audio_start alone is not speaking yet; the first frame is
    act(() => ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 })));
    expect(turn()?.status).toBe('synthesizing');
    act(() => ws.receive(new Int16Array(6000).buffer));
    expect(turn()?.status).toBe('speaking');

    // the frames after the first leave the state alone (no re-render churn for a long reply)
    const before = result.current.turns;
    act(() => {
      ws.receive(new Int16Array(6000).buffer);
      ws.receive(new Int16Array(6000).buffer);
    });
    expect(result.current.turns).toBe(before);

    // the whole clip at audio_end, still speaking until the trace closes the turn
    act(() => ws.receive(JSON.stringify({ type: 'audio_end', n_samples: 18000, n_frames: 3 })));
    expect(turn()?.status).toBe('speaking');
    expect(turn()?.replyAudio).toBeInstanceOf(Blob);
    expect((turn()?.replyAudio as Blob).size).toBe(44 + 18000 * 2);

    act(() => ws.receive(JSON.stringify({ type: 'latency', trace: TRACE })));
    expect(turn()?.status).toBe('done');
    expect(turn()?.trace?.total_ms).toBe(33400);
    expect(result.current.pendingTurn).toBeNull();
    expect(result.current.selectedTurn?.id).toBe(turn()?.id);
    unmount();
  });

  it('fails the turn in flight on a server error and keeps the reply text already shown', () => {
    const { result, ws, unmount } = setup();
    act(() => {
      result.current.sendText('EMI late ho gayi');
    });
    act(() => ws.receive(JSON.stringify({ type: 'reply', reply: REPLY })));
    expect(result.current.turns[0]?.status).toBe('synthesizing');

    act(() => ws.receive(JSON.stringify({ type: 'error', code: 'pipeline_error', message: 'TTS server unreachable' })));
    expect(result.current.turns[0]).toMatchObject({ status: 'error', error: { code: 'pipeline_error', message: 'TTS server unreachable' }, reply: REPLY });
    expect(result.current.pendingTurn).toBeNull();
    expect(result.current.notices).toEqual([]);
    unmount();
  });
});
