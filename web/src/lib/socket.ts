/** The voice WebSocket (src/codemix/apps/server/PROTOCOL.md) as a small event emitter.
 *
 *   const socket = new VoiceSocket();
 *   const player = new StreamingPlayer();
 *   socket.on('reply', (reply) => ...);                       // text first, before any audio
 *   socket.on('audio_start', ({ sample_rate }) => player.start(sample_rate));
 *   socket.on('audio_frame', (pcm16) => player.enqueue(pcm16)); // play as the frames arrive
 *   socket.on('audio', ({ sampleRate, pcm16 }) => encodeWav(pcm16, sampleRate)); // the whole clip
 *   socket.on('audio_end', () => player.end());
 *   socket.connect();
 *   socket.start({ sessionId: newSessionId(), config: 'local_best' });
 *   socket.sendText('Hello andi');
 *
 * Event order per turn, as the server streams it (each stage is sent as soon as it finishes):
 *
 *   1. `transcript`   right after ASR + normalization (typed turns: immediately), before
 *                     retrieval and the LLM
 *   2. `reply`        when the dialogue stack (LLM + guard) is done, before any synthesis
 *   3. `audio_start`  immediately after `reply`, with the sample rate
 *   4. `audio_frame`  once per binary frame (PCM16, <= 250 ms each). The server synthesizes the
 *                     reply a sentence at a time and sends each sentence's frames as it completes,
 *                     so frames come in bursts with possible gaps between sentences; a frame never
 *                     spans two sentences. Playback should start at the first frame and keep
 *                     going as frames arrive, never dropping or reordering them.
 *   5. `audio`        the assembled clip, then `audio_end` with the server's counts
 *   6. `latency`      the trace; its TTS span's `ms` is the full synthesis time and its
 *                     `first_audio_ms` attribute the time to the first frame
 *
 * or exactly one `error` in place of the rest. Reconnects with exponential backoff when the
 * server drops the connection and re-sends the last `start` so the call resumes under the same
 * session id. `state` is readable at any time and observable through `subscribe`
 * (`useSyncExternalStore` friendly). Pure pieces (`parseServerEvent`, `FrameAssembler`) are
 * exported for tests and for anyone who wants the protocol without the connection. */

import { type AgentReply, type Trace, type Transcript, wsUrl } from './api';

// ---- wire types (codemix.domain.events) -----------------------------------------------------

export interface TranscriptEvent {
  type: 'transcript';
  /** `null` when VAD found no speech. */
  transcript: Transcript | null;
}

export interface ReplyEvent {
  type: 'reply';
  reply: AgentReply;
}

export interface AudioStartEvent {
  type: 'audio_start';
  sample_rate: number;
  encoding: 'pcm16';
  channels: 1;
}

export interface AudioEndEvent {
  type: 'audio_end';
  n_samples: number;
  n_frames: number;
}

export interface LatencyEvent {
  type: 'latency';
  trace: Trace;
}

/** PROTOCOL.md "Errors". The socket stays open afterwards. */
export type ErrorCode =
  | 'bad_message'
  | 'unknown_config'
  | 'no_audio'
  | 'bad_audio'
  | 'utterance_too_long'
  | 'pipeline_error';

export interface ServerErrorEvent {
  type: 'error';
  code: ErrorCode | (string & {}) | null;
  message: string;
}

export type ServerEvent =
  | TranscriptEvent
  | ReplyEvent
  | AudioStartEvent
  | AudioEndEvent
  | LatencyEvent
  | ServerErrorEvent;

export type ServerEventType = ServerEvent['type'];

const EVENT_TYPES: ReadonlySet<string> = new Set<ServerEventType>([
  'transcript',
  'reply',
  'audio_start',
  'audio_end',
  'latency',
  'error',
]);

export interface StartMessage {
  type: 'start';
  session_id?: string;
  config?: string;
}

export interface TextMessage {
  type: 'text';
  text: string;
}

export interface EndOfUtteranceMessage {
  type: 'end_of_utterance';
}

export type ClientMessage = StartMessage | TextMessage | EndOfUtteranceMessage;

/** Reply audio assembled from the binary frames between `audio_start` and `audio_end`. */
export interface ReplyAudio {
  sampleRate: number;
  pcm16: Int16Array;
}

/** A text frame that is not a server event. */
export class ProtocolError extends Error {
  readonly raw: string;

  constructor(message: string, raw: string) {
    super(message);
    this.name = 'ProtocolError';
    this.raw = raw;
  }
}

// ---- pure protocol pieces -------------------------------------------------------------------

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** Parses one text frame into a `ServerEvent`, checking the discriminator and the fields each
 * event must carry; throws `ProtocolError` otherwise. */
export function parseServerEvent(raw: string): ServerEvent {
  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch {
    throw new ProtocolError('frame is not JSON', raw);
  }
  if (!isRecord(data) || typeof data.type !== 'string') throw new ProtocolError('frame has no "type"', raw);
  if (!EVENT_TYPES.has(data.type)) throw new ProtocolError(`unknown event type "${data.type}"`, raw);
  const event = data as unknown as ServerEvent;
  switch (event.type) {
    case 'transcript':
      if (event.transcript !== null && !isRecord(event.transcript)) throw new ProtocolError('transcript event without transcript', raw);
      break;
    case 'reply':
      if (!isRecord(event.reply) || typeof event.reply.text !== 'string') throw new ProtocolError('reply event without reply', raw);
      break;
    case 'audio_start':
      if (typeof event.sample_rate !== 'number' || event.sample_rate <= 0) throw new ProtocolError('audio_start without sample_rate', raw);
      break;
    case 'audio_end':
      if (typeof event.n_samples !== 'number' || typeof event.n_frames !== 'number') throw new ProtocolError('audio_end without counts', raw);
      break;
    case 'latency':
      if (!isRecord(event.trace) || !Array.isArray(event.trace.spans)) throw new ProtocolError('latency event without trace', raw);
      break;
    case 'error':
      if (typeof event.message !== 'string') throw new ProtocolError('error event without message', raw);
      if (event.code === undefined) (event as { code: string | null }).code = null;
      break;
  }
  return event;
}

/** Collects the PCM16 frames of one reply: `start(sampleRate)` on `audio_start`, `push` per
 * binary frame (returns the frame as `Int16Array`, which the socket hands to `audio_frame`
 * listeners), `end()` on `audio_end` returns the concatenated audio. Frames outside a reply
 * are ignored (`push` returns null). */
export class FrameAssembler {
  private frames: Int16Array[] = [];
  private sampleRate: number | null = null;
  private samples = 0;

  /** `true` between `start` and `end`. */
  get active(): boolean {
    return this.sampleRate !== null;
  }

  /** Samples received so far in the current reply. */
  get length(): number {
    return this.samples;
  }

  start(sampleRate: number): void {
    this.frames = [];
    this.samples = 0;
    this.sampleRate = sampleRate;
  }

  push(frame: ArrayBuffer | ArrayBufferView): Int16Array | null {
    if (this.sampleRate === null) return null;
    const pcm = toInt16(frame);
    this.frames.push(pcm);
    this.samples += pcm.length;
    return pcm;
  }

  end(): ReplyAudio {
    const sampleRate = this.sampleRate ?? 0;
    const pcm16 = new Int16Array(this.samples);
    let offset = 0;
    for (const frame of this.frames) {
      pcm16.set(frame, offset);
      offset += frame.length;
    }
    this.frames = [];
    this.samples = 0;
    this.sampleRate = null;
    return { sampleRate, pcm16 };
  }

  /** Drops a half-received reply (connection lost mid-stream). */
  reset(): void {
    this.frames = [];
    this.samples = 0;
    this.sampleRate = null;
  }
}

/** A binary frame as little-endian PCM16; an odd trailing byte is dropped. */
export function toInt16(frame: ArrayBuffer | ArrayBufferView): Int16Array {
  const view = frame instanceof ArrayBuffer ? new Uint8Array(frame) : new Uint8Array(frame.buffer, frame.byteOffset, frame.byteLength);
  const length = view.byteLength >> 1;
  if (view.byteOffset % 2 === 0 && view.byteLength % 2 === 0) {
    return new Int16Array(view.buffer, view.byteOffset, length);
  }
  const out = new Int16Array(length);
  const dv = new DataView(view.buffer, view.byteOffset, length * 2);
  for (let i = 0; i < length; i++) out[i] = dv.getInt16(i * 2, true);
  return out;
}

/** Concatenates already-received frames at once (tests, replay). */
export function assembleFrames(frames: ReadonlyArray<ArrayBuffer | ArrayBufferView>, sampleRate: number): ReplyAudio {
  const assembler = new FrameAssembler();
  assembler.start(sampleRate);
  for (const frame of frames) assembler.push(frame);
  return assembler.end();
}

// ---- the connection -------------------------------------------------------------------------

export type SocketState = 'connecting' | 'open' | 'reconnecting' | 'closed';

/** Everything a page can listen to, in the per-turn order of the header comment. `event` fires
 * for every JSON event before its specific listener. `audio_frame` fires per binary frame
 * between `audio_start` and `audio_end` (frames outside a reply are dropped) with the frame's
 * samples and the reply's sample rate, for playback as it arrives; `audio` fires once per
 * reply with the assembled clip, right before `audio_end`. `close` fires when the connection
 * drops (before reconnecting) and when `close()` is called. */
export interface VoiceSocketEvents {
  state: (state: SocketState) => void;
  open: () => void;
  close: (info: { code: number; reason: string; willReconnect: boolean }) => void;
  event: (event: ServerEvent) => void;
  /** ASR + normalization are done; retrieval and the LLM have not run yet. */
  transcript: (transcript: Transcript | null) => void;
  /** The reply text, before any of it is synthesized. */
  reply: (reply: AgentReply) => void;
  /** Right after `reply`: the first frame follows as soon as the first sentence is synthesized. */
  audio_start: (event: AudioStartEvent) => void;
  /** One binary frame (<= 250 ms of PCM16), in order, as it arrives. */
  audio_frame: (pcm16: Int16Array, sampleRate: number) => void;
  /** The whole reply, assembled from the frames (`encodeWav` it for the thread). */
  audio: (audio: ReplyAudio) => void;
  audio_end: (event: AudioEndEvent) => void;
  latency: (trace: Trace) => void;
  /** A server `error` event (the socket stays open). */
  error: (error: ServerErrorEvent) => void;
  /** A text frame we could not parse; the frame is dropped. */
  protocol_error: (error: ProtocolError) => void;
}

export type VoiceSocketEventName = keyof VoiceSocketEvents;

export interface BackoffOptions {
  /** First retry delay (ms). */
  baseMs: number;
  /** Cap on the delay (ms). */
  maxMs: number;
  /** Multiplier per attempt. */
  factor: number;
  /** Random jitter added, as a fraction of the delay (0.2 = ±20 %). */
  jitter: number;
}

export interface VoiceSocketOptions {
  /** Defaults to `wsUrl()` (this origin's `/v1/ws`). */
  url?: string;
  /** Injectable for tests. */
  WebSocket?: typeof WebSocket;
  backoff?: Partial<BackoffOptions>;
  /** Give up reconnecting after this many consecutive failures (default: never). */
  maxRetries?: number;
  /** Re-send the last `start` when the connection reopens (default true), so the server session
   * (which is per connection) resumes the same call and config. */
  resumeOnReconnect?: boolean;
}

export interface StartOptions {
  /** 32 hex chars from `newSessionId()`; reusing an earlier id resumes that dialogue. */
  sessionId?: string;
  /** A name from `/v1/configs`; the server keeps the previous one if this is unknown. */
  config?: string;
}

const DEFAULT_BACKOFF: BackoffOptions = { baseMs: 500, maxMs: 10_000, factor: 2, jitter: 0.2 };

/** Delay before reconnect attempt `attempt` (0-based). Exported for tests. */
export function backoffDelay(attempt: number, opts: BackoffOptions = DEFAULT_BACKOFF, random: () => number = Math.random): number {
  const base = Math.min(opts.maxMs, opts.baseMs * Math.pow(opts.factor, attempt));
  const jitter = base * opts.jitter * (random() * 2 - 1);
  return Math.max(0, Math.round(base + jitter));
}

type Listener = (...args: never[]) => void;

export class VoiceSocket {
  private readonly url: string;
  private readonly WS: typeof WebSocket;
  private readonly backoff: BackoffOptions;
  private readonly maxRetries: number;
  private readonly resumeOnReconnect: boolean;

  private ws: WebSocket | null = null;
  private _state: SocketState = 'closed';
  private listeners = new Map<VoiceSocketEventName, Set<Listener>>();
  private stateListeners = new Set<() => void>();
  private assembler = new FrameAssembler();
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private attempts = 0;
  private wantOpen = false;
  private lastStart: StartMessage | null = null;
  private currentSampleRate = 0;

  constructor(options: VoiceSocketOptions = {}) {
    this.url = options.url ?? (typeof window === 'undefined' ? 'ws://127.0.0.1:8000/v1/ws' : wsUrl());
    this.WS = options.WebSocket ?? globalThis.WebSocket;
    this.backoff = { ...DEFAULT_BACKOFF, ...options.backoff };
    this.maxRetries = options.maxRetries ?? Number.POSITIVE_INFINITY;
    this.resumeOnReconnect = options.resumeOnReconnect ?? true;
  }

  /** `connecting` -> `open`; `reconnecting` while backing off; `closed` before `connect()` and
   * after `close()`. */
  get state(): SocketState {
    return this._state;
  }

  /** The session id of the last `start`, if any. */
  get sessionId(): string | undefined {
    return this.lastStart?.session_id;
  }

  /** The config name of the last `start`, if any. */
  get config(): string | undefined {
    return this.lastStart?.config;
  }

  /** The reply currently streaming in, if any. */
  get receivingAudio(): boolean {
    return this.assembler.active;
  }

  /** Opens the connection (no-op if already open or connecting). */
  connect(): void {
    this.wantOpen = true;
    if (this.ws && (this.ws.readyState === this.WS.CONNECTING || this.ws.readyState === this.WS.OPEN)) return;
    this.clearTimer();
    this.open(this.attempts > 0 ? 'reconnecting' : 'connecting');
  }

  /** Closes for good: no reconnect until `connect()` is called again. */
  close(): void {
    this.wantOpen = false;
    this.attempts = 0;
    this.clearTimer();
    const ws = this.ws;
    this.ws = null;
    this.assembler.reset();
    if (ws) {
      ws.onopen = ws.onmessage = ws.onclose = ws.onerror = null;
      if (ws.readyState === this.WS.OPEN || ws.readyState === this.WS.CONNECTING) ws.close(1000, 'client closed');
      this.emit('close', { code: 1000, reason: 'client closed', willReconnect: false });
    }
    this.setState('closed');
  }

  /** Starts (or resumes) a call. Remembered and re-sent after a reconnect. Returns whether it
   * went out now; if the socket is not open yet it is sent on open. */
  start(opts: StartOptions = {}): boolean {
    const msg: StartMessage = { type: 'start' };
    if (opts.sessionId) msg.session_id = opts.sessionId;
    if (opts.config) msg.config = opts.config;
    this.lastStart = msg;
    this.assembler.reset();
    return this.sendJson(msg);
  }

  /** A typed caller turn; the server answers with the same events as a spoken one. */
  sendText(text: string): boolean {
    return this.sendJson({ type: 'text', text });
  }

  /** Caller audio: 16 kHz mono PCM16 (see `Recorder` in audio.ts). Dropped when not open. */
  sendAudioFrame(frame: ArrayBuffer | ArrayBufferView): boolean {
    if (!this.ws || this.ws.readyState !== this.WS.OPEN) return false;
    this.ws.send(frame instanceof ArrayBuffer ? frame : new Uint8Array(frame.buffer, frame.byteOffset, frame.byteLength));
    return true;
  }

  /** The caller stopped speaking: run the pipeline on the buffered audio. */
  endOfUtterance(): boolean {
    return this.sendJson({ type: 'end_of_utterance' });
  }

  /** Subscribes; returns the unsubscribe function. */
  on<K extends VoiceSocketEventName>(name: K, fn: VoiceSocketEvents[K]): () => void {
    let set = this.listeners.get(name);
    if (!set) this.listeners.set(name, (set = new Set()));
    set.add(fn as Listener);
    return () => this.off(name, fn);
  }

  off<K extends VoiceSocketEventName>(name: K, fn: VoiceSocketEvents[K]): void {
    this.listeners.get(name)?.delete(fn as Listener);
  }

  /** `useSyncExternalStore(socket.subscribe, () => socket.state)`. */
  readonly subscribe = (listener: () => void): (() => void) => {
    this.stateListeners.add(listener);
    return () => {
      this.stateListeners.delete(listener);
    };
  };

  // ---- internals ------------------------------------------------------------------------------

  private open(state: SocketState): void {
    this.setState(state);
    let ws: WebSocket;
    try {
      ws = new this.WS(this.url);
    } catch {
      this.scheduleReconnect(1006, 'could not create socket');
      return;
    }
    ws.binaryType = 'arraybuffer';
    this.ws = ws;
    ws.onopen = () => {
      if (this.ws !== ws) return;
      const resumed = this.attempts > 0;
      this.attempts = 0;
      this.setState('open');
      if (this.lastStart && (resumed ? this.resumeOnReconnect : true)) this.sendJson(this.lastStart);
      this.emit('open');
    };
    ws.onmessage = (ev: MessageEvent) => {
      if (this.ws !== ws) return;
      this.receive(ev.data);
    };
    ws.onerror = () => {
      // The close event that follows carries the reconnect decision.
    };
    ws.onclose = (ev: CloseEvent) => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.assembler.reset();
      this.scheduleReconnect(ev.code, ev.reason);
    };
  }

  private scheduleReconnect(code: number, reason: string): void {
    const willReconnect = this.wantOpen && this.attempts < this.maxRetries;
    this.emit('close', { code, reason, willReconnect });
    if (!willReconnect) {
      this.setState('closed');
      return;
    }
    const delay = backoffDelay(this.attempts, this.backoff);
    this.attempts += 1;
    this.setState('reconnecting');
    this.clearTimer();
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.wantOpen) this.open('reconnecting');
    }, delay);
  }

  private clearTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private sendJson(msg: ClientMessage): boolean {
    if (!this.ws || this.ws.readyState !== this.WS.OPEN) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }

  private receive(data: unknown): void {
    if (typeof data === 'string') {
      let event: ServerEvent;
      try {
        event = parseServerEvent(data);
      } catch (err) {
        if (err instanceof ProtocolError) this.emit('protocol_error', err);
        return;
      }
      this.dispatch(event);
      return;
    }
    if (data instanceof ArrayBuffer) {
      const pcm = this.assembler.push(data);
      if (pcm) this.emit('audio_frame', pcm, this.currentSampleRate);
      return;
    }
    if (typeof Blob !== 'undefined' && data instanceof Blob) {
      // binaryType is 'arraybuffer', so this only happens with a non-compliant WebSocket.
      void data.arrayBuffer().then((buf) => this.receive(buf));
    }
  }

  private dispatch(event: ServerEvent): void {
    this.emit('event', event);
    switch (event.type) {
      case 'transcript':
        this.emit('transcript', event.transcript);
        break;
      case 'reply':
        this.emit('reply', event.reply);
        break;
      case 'audio_start':
        this.currentSampleRate = event.sample_rate;
        this.assembler.start(event.sample_rate);
        this.emit('audio_start', event);
        break;
      case 'audio_end': {
        const audio = this.assembler.active ? this.assembler.end() : { sampleRate: this.currentSampleRate, pcm16: new Int16Array(0) };
        this.emit('audio', audio);
        this.emit('audio_end', event);
        break;
      }
      case 'latency':
        this.emit('latency', event.trace);
        break;
      case 'error':
        this.assembler.reset();
        this.emit('error', event);
        break;
    }
  }

  private setState(state: SocketState): void {
    if (state === this._state) return;
    this._state = state;
    for (const fn of this.stateListeners) fn();
    this.emit('state', state);
  }

  private emit<K extends VoiceSocketEventName>(name: K, ...args: Parameters<VoiceSocketEvents[K]>): void {
    const set = this.listeners.get(name);
    if (!set) return;
    for (const fn of Array.from(set)) {
      try {
        (fn as (...a: Parameters<VoiceSocketEvents[K]>) => void)(...args);
      } catch (err) {
        console.error(`VoiceSocket ${name} listener failed`, err);
      }
    }
  }
}
