import { describe, expect, it, vi } from 'vitest';

import { assembleFrames, backoffDelay, FrameAssembler, parseServerEvent, ProtocolError, type ServerEvent, VoiceSocket } from './socket';

function pcmFrame(values: number[]): ArrayBuffer {
  return new Int16Array(values).buffer;
}

describe('parseServerEvent', () => {
  it('parses every event type', () => {
    const events: ServerEvent[] = [
      { type: 'transcript', transcript: { text: 'hi', confidence: 0.9, audio_ms: 1200, lang_tags: ['hi-en'] } },
      { type: 'transcript', transcript: null },
      { type: 'reply', reply: { text: 'Namaste', emotion: 'cheerful', action: 'continue', citations: ['faq#1'] } },
      { type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 },
      { type: 'audio_end', n_samples: 48000, n_frames: 8 },
      { type: 'latency', trace: { trace_id: 't1', spans: [{ stage: 'asr', ms: 120, cold: false, model_version: 'w', attributes: {} }], total_ms: 120 } },
      { type: 'error', code: 'no_audio', message: 'end_of_utterance with no audio' },
    ];
    for (const event of events) expect(parseServerEvent(JSON.stringify(event))).toEqual(event);
  });

  it('defaults a missing error code to null', () => {
    expect(parseServerEvent('{"type":"error","message":"boom"}')).toEqual({ type: 'error', message: 'boom', code: null });
  });

  it('rejects frames that are not events', () => {
    expect(() => parseServerEvent('not json')).toThrow(ProtocolError);
    expect(() => parseServerEvent('{"foo":1}')).toThrow(ProtocolError);
    expect(() => parseServerEvent('{"type":"dance"}')).toThrow(ProtocolError);
    expect(() => parseServerEvent('{"type":"audio_start"}')).toThrow(ProtocolError);
    expect(() => parseServerEvent('{"type":"reply","reply":{}}')).toThrow(ProtocolError);
  });
});

describe('FrameAssembler', () => {
  it('concatenates frames between start and end', () => {
    const a = new FrameAssembler();
    expect(a.push(pcmFrame([1, 2]))).toBeNull(); // nothing started: ignored
    a.start(24000);
    a.push(pcmFrame([1, 2, 3]));
    a.push(pcmFrame([4, 5]));
    expect(a.length).toBe(5);
    const audio = a.end();
    expect(audio.sampleRate).toBe(24000);
    expect(Array.from(audio.pcm16)).toEqual([1, 2, 3, 4, 5]);
    expect(a.active).toBe(false);
  });

  it('drops an odd trailing byte and handles offset views', () => {
    const bytes = new Uint8Array([0, 0, 1, 0, 2, 0, 9]); // three samples + one stray byte
    const audio = assembleFrames([bytes.buffer, new Uint8Array(bytes.buffer, 2, 2)], 16000);
    expect(Array.from(audio.pcm16)).toEqual([0, 1, 2, 1]);
  });
});

describe('backoffDelay', () => {
  it('grows exponentially and caps', () => {
    const noJitter = () => 0.5;
    expect(backoffDelay(0, { baseMs: 500, maxMs: 10_000, factor: 2, jitter: 0 }, noJitter)).toBe(500);
    expect(backoffDelay(3, { baseMs: 500, maxMs: 10_000, factor: 2, jitter: 0 }, noJitter)).toBe(4000);
    expect(backoffDelay(10, { baseMs: 500, maxMs: 10_000, factor: 2, jitter: 0 }, noJitter)).toBe(10_000);
  });
});

/** A WebSocket double: records sends, lets the test push frames and close it. */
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

  drop(code = 1006) {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.({ code, reason: '' } as CloseEvent);
  }

  send(data: string | ArrayBuffer | ArrayBufferView) {
    this.sent.push(data);
  }

  close(code?: number, reason?: string) {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.({ code: code ?? 1000, reason: reason ?? '' } as CloseEvent);
  }
}

function makeSocket() {
  FakeWebSocket.instances = [];
  const socket = new VoiceSocket({ url: 'ws://test/v1/ws', WebSocket: FakeWebSocket as unknown as typeof WebSocket, backoff: { baseMs: 10, maxMs: 20, jitter: 0 } });
  return socket;
}

describe('VoiceSocket', () => {
  it('assembles a reply from the frames between audio_start and audio_end', () => {
    const socket = makeSocket();
    const states: string[] = [];
    socket.on('state', (s) => states.push(s));
    const onAudio = vi.fn();
    const onFrame = vi.fn();
    const onReply = vi.fn();
    socket.on('audio', onAudio);
    socket.on('audio_frame', onFrame);
    socket.on('reply', onReply);

    socket.connect();
    const ws = FakeWebSocket.instances[0];
    if (!ws) throw new Error('no socket created');
    expect(ws.binaryType).toBe('arraybuffer');
    expect(socket.state).toBe('connecting');
    ws.open();
    expect(socket.state).toBe('open');

    socket.start({ sessionId: 'a'.repeat(32), config: 'baseline' });
    socket.sendText('hello');
    expect(ws.sent).toEqual([JSON.stringify({ type: 'start', session_id: 'a'.repeat(32), config: 'baseline' }), JSON.stringify({ type: 'text', text: 'hello' })]);

    ws.receive(JSON.stringify({ type: 'reply', reply: { text: 'hi', emotion: 'neutral', action: 'continue', citations: [] } }));
    ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 }));
    ws.receive(pcmFrame([10, 20, 30]));
    ws.receive(pcmFrame([40]));
    ws.receive(JSON.stringify({ type: 'audio_end', n_samples: 4, n_frames: 2 }));

    expect(onReply).toHaveBeenCalledWith({ text: 'hi', emotion: 'neutral', action: 'continue', citations: [] });
    expect(onFrame).toHaveBeenCalledTimes(2);
    expect(onFrame.mock.calls[0]?.[1]).toBe(24000);
    expect(onAudio).toHaveBeenCalledTimes(1);
    const audio = onAudio.mock.calls[0]?.[0] as { sampleRate: number; pcm16: Int16Array };
    expect(audio.sampleRate).toBe(24000);
    expect(Array.from(audio.pcm16)).toEqual([10, 20, 30, 40]);
    expect(states).toEqual(['connecting', 'open']);
  });

  it('emits the events of a turn in the streaming order: text first, then one audio_frame per binary frame, the clip, audio_end, latency', () => {
    const socket = makeSocket();
    const order: string[] = [];
    const frames: number[][] = [];
    socket.on('transcript', () => order.push('transcript'));
    socket.on('reply', () => order.push('reply'));
    socket.on('audio_start', (event) => order.push(`audio_start@${event.sample_rate}`));
    socket.on('audio_frame', (pcm16, sampleRate) => {
      order.push(`audio_frame@${sampleRate}`);
      frames.push(Array.from(pcm16));
    });
    socket.on('audio', (audio) => order.push(`audio:${audio.pcm16.length}`));
    socket.on('audio_end', (event) => order.push(`audio_end:${event.n_frames}`));
    socket.on('latency', () => order.push('latency'));

    socket.connect();
    const ws = FakeWebSocket.instances[0];
    if (!ws) throw new Error('no socket created');
    ws.open();

    ws.receive(pcmFrame([99])); // a binary frame outside a reply is dropped
    ws.receive(JSON.stringify({ type: 'transcript', transcript: { text: 'hi', confidence: 1, audio_ms: 0, lang_tags: [] } }));
    ws.receive(JSON.stringify({ type: 'reply', reply: { text: 'Namaste. Ela unnaru?', emotion: 'neutral', action: 'continue', citations: [] } }));
    ws.receive(JSON.stringify({ type: 'audio_start', sample_rate: 24000, encoding: 'pcm16', channels: 1 }));
    ws.receive(pcmFrame([1, 2])); // sentence 1
    ws.receive(pcmFrame([3])); // sentence 2, arriving later
    ws.receive(JSON.stringify({ type: 'audio_end', n_samples: 3, n_frames: 2 }));
    ws.receive(JSON.stringify({ type: 'latency', trace: { trace_id: 't', spans: [{ stage: 'tts', ms: 3000, cold: false, model_version: 'parler', attributes: { first_audio_ms: 900 } }], total_ms: 3000 } }));

    expect(order).toEqual(['transcript', 'reply', 'audio_start@24000', 'audio_frame@24000', 'audio_frame@24000', 'audio:3', 'audio_end:2', 'latency']);
    expect(frames).toEqual([[1, 2], [3]]);
    expect(socket.receivingAudio).toBe(false);
  });

  it('reconnects with backoff and re-sends start', () => {
    vi.useFakeTimers();
    try {
      const socket = makeSocket();
      const closes: boolean[] = [];
      socket.on('close', (info) => closes.push(info.willReconnect));
      socket.connect();
      const first = FakeWebSocket.instances[0];
      if (!first) throw new Error('no socket created');
      first.open();
      socket.start({ sessionId: 'b'.repeat(32) });

      first.drop();
      expect(socket.state).toBe('reconnecting');
      expect(closes).toEqual([true]);
      expect(FakeWebSocket.instances).toHaveLength(1);

      vi.advanceTimersByTime(10);
      expect(FakeWebSocket.instances).toHaveLength(2);
      const second = FakeWebSocket.instances[1];
      if (!second) throw new Error('no reconnect socket');
      second.open();
      expect(socket.state).toBe('open');
      expect(second.sent).toEqual([JSON.stringify({ type: 'start', session_id: 'b'.repeat(32) })]);

      socket.close();
      expect(socket.state).toBe('closed');
      vi.advanceTimersByTime(1000);
      expect(FakeWebSocket.instances).toHaveLength(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('drops audio frames while not open and reports it', () => {
    const socket = makeSocket();
    expect(socket.sendAudioFrame(pcmFrame([1]))).toBe(false);
    expect(socket.endOfUtterance()).toBe(false);
  });
});
