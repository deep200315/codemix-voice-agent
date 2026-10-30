import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { VoiceSocket } from '@/lib/socket';
import { FakeAudioContext } from '@/test/fakeAudioContext';

import { useReplyPlayback } from './useReplyPlayback';

/** A WebSocket double (as in lib/socket.test.ts). */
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
}

/** The shared `getAudioContext()` news up `AudioContext`: hand it the fake and keep a handle. The
 * shared context lives across tests, so each test closes its own and the next gets a fresh one. */
let contexts: FakeAudioContext[] = [];

function setup(pendingTurnId: string | null = 'turn_1') {
  FakeWebSocket.instances = [];
  const socket = new VoiceSocket({ url: 'ws://test/v1/ws', WebSocket: FakeWebSocket as unknown as typeof WebSocket });
  socket.connect();
  const ws = FakeWebSocket.instances[0];
  if (!ws) throw new Error('no socket created');
  ws.open();
  const hook = renderHook(() => useReplyPlayback(socket, pendingTurnId));
  return { ...hook, socket, ws };
}

describe('useReplyPlayback', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal(
      'AudioContext',
      class extends FakeAudioContext {
        constructor() {
          super();
          contexts.push(this);
        }
      },
    );
  });

  afterEach(() => {
    for (const ctx of contexts) ctx.state = 'closed';
    contexts = [];
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('plays the pending turn as its frames arrive and goes idle once the stream has played out', () => {
    const { result, ws, unmount } = setup('turn_1');
    expect(result.current).toMatchObject({ turnId: null, state: 'idle', supported: true });

    act(() => ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 })));
    expect(result.current).toMatchObject({ turnId: 'turn_1', state: 'playing', playedSeconds: 0, queuedSeconds: 0 });
    const ctx = contexts[0];
    if (!ctx) throw new Error('no AudioContext was created');

    act(() => {
      ws.receive(new Int16Array(6000).buffer); // 250 ms
      ws.receive(new Int16Array(6000).buffer);
    });
    expect(ctx.sources[0]?.startedAt).toBeCloseTo(0.02, 6);
    expect(ctx.sources[1]?.startedAt).toBeCloseTo(0.27, 6);
    expect(result.current.queuedSeconds).toBe(0.5);

    act(() => ws.receive(JSON.stringify({ type: 'audio_end', n_samples: 12000, n_frames: 2 })));
    expect(result.current.state).toBe('playing'); // the tail is still being spoken
    act(() => {
      ctx.currentTime = 1;
      for (const source of ctx.sources) source.finish();
    });
    expect(result.current).toMatchObject({ turnId: 'turn_1', state: 'idle', playedSeconds: 0.5, queuedSeconds: 0.5 });
    unmount();
  });

  it('reports blocked under the autoplay policy, resumes from the card, and drops a never-played queue at audio_end', () => {
    const { result, ws, unmount } = setup('turn_2');
    act(() => ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 })));
    const ctx = contexts[0];
    if (!ctx) throw new Error('no AudioContext was created');
    // Chrome: a context created without a gesture is suspended and resume() hangs.
    ctx.state = 'suspended';
    ctx.allowResume = false;
    act(() => {
      result.current.stop();
    });
    act(() => ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 })));
    act(() => ws.receive(new Int16Array(6000).buffer));
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current).toMatchObject({ turnId: 'turn_2', state: 'blocked' });

    ctx.allowResume = true;
    act(() => {
      result.current.resume();
    });
    expect(result.current.state).toBe('playing');

    // still blocked when the clip completes: the clip player takes over, the queue is dropped
    ctx.state = 'suspended';
    ctx.allowResume = false;
    act(() => {
      result.current.stop();
    });
    act(() => ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 })));
    act(() => ws.receive(new Int16Array(6000).buffer));
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.state).toBe('blocked');
    const queued = ctx.sources.filter((s) => !s.stopped);
    expect(queued).toHaveLength(1);
    act(() => ws.receive(JSON.stringify({ type: 'audio_end', n_samples: 6000, n_frames: 1 })));
    expect(result.current.state).toBe('idle');
    expect(queued.every((s) => s.stopped)).toBe(true);
    unmount();
  });

  it('stops on a server error, a dropped connection and New call', () => {
    const { result, ws, unmount } = setup('turn_3');
    act(() => {
      ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 }));
      ws.receive(new Int16Array(6000).buffer);
    });
    const ctx = contexts[0];
    if (!ctx) throw new Error('no AudioContext was created');
    expect(result.current.state).toBe('playing');

    act(() => ws.receive(JSON.stringify({ type: 'error', code: 'pipeline_error', message: 'TTS failed' })));
    expect(result.current.state).toBe('idle');
    expect(ctx.sources[0]?.stopped).toBe(true);

    act(() => {
      ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 }));
      ws.receive(new Int16Array(6000).buffer);
    });
    expect(result.current.state).toBe('playing');
    act(() => ws.close(1006));
    expect(result.current.state).toBe('idle');

    act(() => {
      result.current.stop();
    });
    expect(result.current).toMatchObject({ turnId: null, state: 'idle', playedSeconds: 0, queuedSeconds: 0 });
    unmount();
  });

  it('is unsupported without an AudioContext and then never claims a turn', () => {
    vi.stubGlobal('AudioContext', undefined);
    const { result, ws, unmount } = setup('turn_4');
    expect(result.current.supported).toBe(false);
    act(() => {
      ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 }));
      ws.receive(new Int16Array(6000).buffer);
    });
    expect(result.current).toMatchObject({ turnId: null, state: 'idle' });
    unmount();
  });
});
