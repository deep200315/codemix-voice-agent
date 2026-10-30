/** Microphone capture and PCM playback (web/DESIGN.md "Audio").
 *
 * Capture: `getUserMedia` -> `AudioContext` -> `AudioWorklet` (inline module via a Blob URL;
 * `ScriptProcessorNode` when worklets are unavailable) -> mono float -> 16 kHz -> PCM16 ->
 * `onFrame` every ~250 ms, plus a live RMS level for the meter ring. Playback: an
 * `AudioBuffer` at the reply's sample rate. The pure helpers at the top are what the tests
 * cover; nothing in them touches the DOM. */

export const TARGET_SAMPLE_RATE = 16_000;
export const DEFAULT_FRAME_MS = 250;

// ---- pure helpers ------------------------------------------------------------------------------

/** Float samples in [-1, 1] -> little-endian PCM16 (scaled by 32768, clamped), the inverse of
 * `pcm16ToFloat` and of the server's `audio.io.float_to_pcm16`. */
export function floatToPcm16(float32: Float32Array): Int16Array<ArrayBuffer> {
  const out = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    out[i] = Math.max(-32768, Math.min(32767, Math.round((float32[i] ?? 0) * 32768)));
  }
  return out;
}

/** PCM16 -> float samples in [-1, 1]. */
export function pcm16ToFloat(pcm16: Int16Array): Float32Array<ArrayBuffer> {
  const out = new Float32Array(pcm16.length);
  for (let i = 0; i < pcm16.length; i++) out[i] = (pcm16[i] ?? 0) / 32768;
  return out;
}

/** Number of output samples when resampling `n` input samples. */
export function resampledLength(n: number, inputRate: number, outputRate: number = TARGET_SAMPLE_RATE): number {
  return Math.floor((n * outputRate) / inputRate);
}

/** Resamples mono float audio. Downsampling averages the input samples that fall into each
 * output sample (a box filter, which tames aliasing enough for speech); upsampling
 * interpolates linearly. `inputRate === outputRate` copies. */
export function resample(input: Float32Array, inputRate: number, outputRate: number = TARGET_SAMPLE_RATE): Float32Array<ArrayBuffer> {
  if (inputRate === outputRate) return new Float32Array(input);
  const length = resampledLength(input.length, inputRate, outputRate);
  const out = new Float32Array(length);
  const ratio = inputRate / outputRate;
  if (ratio > 1) {
    for (let i = 0; i < length; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(input.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j++) sum += input[j] ?? 0;
      out[i] = sum / (end - start);
    }
  } else {
    for (let i = 0; i < length; i++) {
      const pos = i * ratio;
      const j = Math.floor(pos);
      const frac = pos - j;
      const a = input[j] ?? 0;
      const b = input[Math.min(input.length - 1, j + 1)] ?? a;
      out[i] = a + (b - a) * frac;
    }
  }
  return out;
}

/** Mono float at `inputRate` -> PCM16 at 16 kHz, the format the server expects. */
export function floatTo16kPcm16(float32: Float32Array, inputRate: number): Int16Array<ArrayBuffer> {
  return floatToPcm16(resample(float32, inputRate, TARGET_SAMPLE_RATE));
}

/** Root mean square of a block, in [0, 1]. */
export function rms(samples: Float32Array): number {
  if (samples.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i] ?? 0;
    sum += s * s;
  }
  return Math.sqrt(sum / samples.length);
}

/** Streaming resampler: feeds blocks of any size, keeps the fractional read position, and
 * returns whatever output samples are complete. */
export class Resampler {
  private carry: Float32Array = new Float32Array(0);
  /** Input samples consumed before `carry[0]`, so output positions stay aligned across blocks. */
  private consumed = 0;
  private produced = 0;
  readonly ratio: number;

  constructor(
    readonly inputRate: number,
    readonly outputRate: number = TARGET_SAMPLE_RATE,
  ) {
    this.ratio = inputRate / outputRate;
  }

  push(block: Float32Array): Float32Array {
    if (this.inputRate === this.outputRate) return new Float32Array(block);
    const input = concat(this.carry, block);
    const available = this.consumed + input.length;
    // Output n covers input [n*ratio, (n+1)*ratio); emit while the whole window has arrived.
    const nOut = Math.max(0, Math.floor(available / this.ratio) - this.produced);
    const out = new Float32Array(nOut);
    let lastEnd = this.consumed;
    for (let k = 0; k < nOut; k++) {
      const n = this.produced + k;
      const start = Math.floor(n * this.ratio);
      const end = Math.max(start + 1, Math.floor((n + 1) * this.ratio));
      if (this.ratio > 1) {
        let sum = 0;
        for (let j = start; j < end; j++) sum += input[j - this.consumed] ?? 0;
        out[k] = sum / (end - start);
      } else {
        const pos = n * this.ratio;
        const j = Math.floor(pos);
        const a = input[j - this.consumed] ?? 0;
        const b = input[j + 1 - this.consumed] ?? a;
        out[k] = a + (b - a) * (pos - j);
      }
      lastEnd = this.ratio > 1 ? end : start;
    }
    this.produced += nOut;
    this.carry = input.slice(lastEnd - this.consumed);
    this.consumed = lastEnd;
    return out;
  }

  /** Whatever input is still buffered, resampled (the tail of an utterance). */
  flush(): Float32Array {
    const tail = this.carry;
    this.carry = new Float32Array(0);
    this.consumed = 0;
    this.produced = 0;
    return tail.length ? resample(tail, this.inputRate, this.outputRate) : new Float32Array(0);
  }
}

function concat(a: Float32Array, b: Float32Array): Float32Array {
  if (a.length === 0) return b;
  const out = new Float32Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}

/** Concatenates PCM16 chunks. */
export function concatPcm16(chunks: readonly Int16Array[]): Int16Array<ArrayBuffer> {
  let n = 0;
  for (const c of chunks) n += c.length;
  const out = new Int16Array(n);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

/** A 44-byte RIFF/WAVE header plus the PCM16 data, mono. */
export function encodeWavBytes(pcm16: Int16Array, sampleRate: number, channels = 1): Uint8Array<ArrayBuffer> {
  const dataBytes = pcm16.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeAscii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true); // fmt chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * channels * 2, true); // byte rate
  view.setUint16(32, channels * 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(36, 'data');
  view.setUint32(40, dataBytes, true);
  for (let i = 0; i < pcm16.length; i++) view.setInt16(44 + i * 2, pcm16[i] ?? 0, true);
  return new Uint8Array(buffer);
}

/** PCM16 -> `audio/wav` Blob for players, downloads and the call thread. */
export function encodeWav(pcm16: Int16Array, sampleRate: number): Blob {
  return new Blob([encodeWavBytes(pcm16, sampleRate)], { type: 'audio/wav' });
}

/** Parses a mono/stereo PCM16 WAV (the format the server writes) back into samples. Throws on
 * anything else. Used to draw waveforms without an `AudioContext`. */
export function decodeWav(bytes: ArrayBuffer): { sampleRate: number; pcm16: Int16Array<ArrayBuffer> } {
  const view = new DataView(bytes);
  const tag = (offset: number) => String.fromCharCode(view.getUint8(offset), view.getUint8(offset + 1), view.getUint8(offset + 2), view.getUint8(offset + 3));
  if (bytes.byteLength < 44 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('not a WAV file');
  let offset = 12;
  let sampleRate = 0;
  let channels = 1;
  let bits = 16;
  while (offset + 8 <= bytes.byteLength) {
    const id = tag(offset);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === 'fmt ') {
      if (view.getUint16(body, true) !== 1) throw new Error('WAV is not PCM');
      channels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      bits = view.getUint16(body + 14, true);
    } else if (id === 'data') {
      if (bits !== 16) throw new Error(`unsupported WAV bit depth ${bits}`);
      const end = Math.min(bytes.byteLength, body + size);
      const frames = Math.floor((end - body) / (2 * channels));
      const pcm16 = new Int16Array(frames);
      for (let i = 0; i < frames; i++) {
        // mix down to mono
        let sum = 0;
        for (let c = 0; c < channels; c++) sum += view.getInt16(body + (i * channels + c) * 2, true);
        pcm16[i] = Math.round(sum / channels);
      }
      return { sampleRate, pcm16 };
    }
    offset = body + size + (size % 2);
  }
  throw new Error('WAV has no data chunk');
}

/** `bars` peak levels in [0, 1] for a waveform strip: each bar is the RMS of its slice of the
 * signal, normalised so the loudest bar is 1. Silence gives all zeros. */
export function computeWaveform(samples: Float32Array, bars: number): number[] {
  const out: number[] = new Array<number>(bars).fill(0);
  if (samples.length === 0 || bars <= 0) return out;
  const step = samples.length / bars;
  let peak = 0;
  for (let b = 0; b < bars; b++) {
    const start = Math.floor(b * step);
    const end = Math.max(start + 1, Math.floor((b + 1) * step));
    let sum = 0;
    for (let i = start; i < end && i < samples.length; i++) {
      const s = samples[i] ?? 0;
      sum += s * s;
    }
    const level = Math.sqrt(sum / (end - start));
    out[b] = level;
    if (level > peak) peak = level;
  }
  if (peak > 0) for (let b = 0; b < bars; b++) out[b] = (out[b] ?? 0) / peak;
  return out;
}

// ---- playback -----------------------------------------------------------------------------------

let sharedContext: AudioContext | null = null;

/** One `AudioContext` for playback and decoding, created on first use (after a user gesture). */
export function getAudioContext(): AudioContext {
  if (!sharedContext || sharedContext.state === 'closed') sharedContext = new AudioContext();
  if (sharedContext.state === 'suspended') void sharedContext.resume();
  return sharedContext;
}

export interface Playback {
  /** Stops now; `done` resolves. */
  stop: () => void;
  /** Resolves when playback ends or is stopped. */
  done: Promise<void>;
  /** Seconds of audio. */
  duration: number;
}

/** Plays PCM16 at `sampleRate` through an `AudioBuffer`. */
export function playPcm16(pcm16: Int16Array, sampleRate: number, context: AudioContext = getAudioContext()): Playback {
  const duration = pcm16.length / sampleRate;
  if (pcm16.length === 0) return { stop: () => {}, done: Promise.resolve(), duration: 0 };
  const buffer = context.createBuffer(1, pcm16.length, sampleRate);
  buffer.copyToChannel(pcm16ToFloat(pcm16), 0);
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  let finished = false;
  let resolveDone: () => void = () => {};
  const done = new Promise<void>((resolve) => {
    resolveDone = resolve;
  });
  const finish = () => {
    if (finished) return;
    finished = true;
    source.disconnect();
    resolveDone();
  };
  source.onended = finish;
  source.start();
  return {
    stop: () => {
      if (finished) return;
      try {
        source.stop();
      } catch {
        // already stopped
      }
      finish();
    },
    done,
    duration,
  };
}

/** Decodes a clip (WAV or anything the browser can decode) to mono float samples. Falls back
 * to the pure WAV parser when there is no `AudioContext`. */
export async function decodeToFloat(source: Blob | ArrayBuffer): Promise<{ samples: Float32Array; sampleRate: number }> {
  const bytes = source instanceof ArrayBuffer ? source : await source.arrayBuffer();
  if (typeof AudioContext !== 'undefined') {
    try {
      const buffer = await getAudioContext().decodeAudioData(bytes.slice(0));
      return { samples: buffer.getChannelData(0), sampleRate: buffer.sampleRate };
    } catch {
      // fall through to the WAV parser
    }
  }
  const { sampleRate, pcm16 } = decodeWav(bytes);
  return { samples: pcm16ToFloat(pcm16), sampleRate };
}

// ---- capture --------------------------------------------------------------------------------------

export type RecorderState = 'idle' | 'starting' | 'recording' | 'stopping';

export interface RecorderOptions {
  /** PCM16 at 16 kHz, every `frameMs` (default 250 ms); send it with `VoiceSocket.sendAudioFrame`. */
  onFrame: (pcm16: Int16Array) => void;
  /** Smoothed RMS of the microphone input, in [0, 1], a few times per frame. */
  onLevel?: (level: number) => void;
  /** Called when the input device disappears mid-recording. */
  onEnded?: () => void;
  frameMs?: number;
  /** A specific input device (`MediaDeviceInfo.deviceId`). */
  deviceId?: string;
}

export interface Recording {
  /** The whole utterance at 16 kHz, for the thread's clip (`encodeWav(pcm16, 16000)`). */
  pcm16: Int16Array;
  sampleRate: number;
  durationMs: number;
}

const WORKLET_SOURCE = `
class CodemixCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunks = [];
    this.length = 0;
    this.flushAt = 2048;
  }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel && channel.length) {
      this.chunks.push(new Float32Array(channel));
      this.length += channel.length;
      if (this.length >= this.flushAt) {
        const out = new Float32Array(this.length);
        let offset = 0;
        for (const c of this.chunks) { out.set(c, offset); offset += c.length; }
        this.chunks = [];
        this.length = 0;
        this.port.postMessage(out, [out.buffer]);
      }
    }
    return true;
  }
}
registerProcessor('codemix-capture', CodemixCapture);
`;

let workletUrl: string | null = null;

function getWorkletUrl(): string {
  if (!workletUrl) workletUrl = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: 'application/javascript' }));
  return workletUrl;
}

/** Microphone -> 16 kHz PCM16 frames. One instance per recording session is fine; `start`
 * asks for the mic (the browser prompts once), `stop` flushes the last partial frame, returns
 * the full clip and releases the device. */
export class Recorder {
  private readonly opts: Required<Pick<RecorderOptions, 'frameMs'>> & RecorderOptions;
  private context: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private node: AudioWorkletNode | ScriptProcessorNode | null = null;
  private sink: GainNode | null = null;
  private resampler: Resampler | null = null;
  private pending: Float32Array[] = [];
  private pendingLength = 0;
  private frameSamples = 0;
  private recorded: Int16Array[] = [];
  private _level = 0;
  private _state: RecorderState = 'idle';
  private _startedAt: number | null = null;

  constructor(opts: RecorderOptions) {
    this.opts = { frameMs: DEFAULT_FRAME_MS, ...opts };
  }

  get state(): RecorderState {
    return this._state;
  }

  /** Smoothed input level in [0, 1]. */
  get level(): number {
    return this._level;
  }

  /** `performance.now()` when recording began, for the elapsed-time display. */
  get startedAt(): number | null {
    return this._startedAt;
  }

  /** `true` when this browser can capture at all. */
  static get supported(): boolean {
    return (
      typeof navigator !== 'undefined' &&
      !!navigator.mediaDevices &&
      typeof navigator.mediaDevices.getUserMedia === 'function' &&
      typeof AudioContext !== 'undefined'
    );
  }

  async start(): Promise<void> {
    if (this._state !== 'idle') throw new Error(`Recorder.start while ${this._state}`);
    this._state = 'starting';
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          ...(this.opts.deviceId ? { deviceId: { exact: this.opts.deviceId } } : {}),
        },
      });
      // Asking for 16 kHz lets the browser resample for us where it can; whatever rate we get,
      // the Resampler brings it to 16 kHz (a no-op when they match).
      this.context = createCaptureContext();
      const context = this.context;
      if (context.state === 'suspended') await context.resume();
      this.resampler = new Resampler(context.sampleRate, TARGET_SAMPLE_RATE);
      this.frameSamples = Math.round((TARGET_SAMPLE_RATE * this.opts.frameMs) / 1000);
      this.source = context.createMediaStreamSource(this.stream);
      this.sink = context.createGain();
      this.sink.gain.value = 0; // keep the graph alive without feedback into the speakers
      this.sink.connect(context.destination);
      this.node = await this.createNode(context);
      this.source.connect(this.node);
      this.node.connect(this.sink);
      const track = this.stream.getAudioTracks()[0];
      if (track) {
        track.onended = () => {
          if (this._state === 'recording') this.opts.onEnded?.();
        };
      }
      this._startedAt = performance.now();
      this._state = 'recording';
    } catch (err) {
      await this.release();
      this._state = 'idle';
      throw err;
    }
  }

  /** Flushes the last partial frame through `onFrame`, releases the microphone and returns
   * the whole clip. Safe to call twice. */
  async stop(): Promise<Recording> {
    if (this._state === 'idle') return { pcm16: new Int16Array(0), sampleRate: TARGET_SAMPLE_RATE, durationMs: 0 };
    this._state = 'stopping';
    const tail = this.resampler ? this.resampler.flush() : new Float32Array(0);
    if (tail.length) this.pushResampled(tail);
    this.flushPending(true);
    const durationMs = this._startedAt === null ? 0 : performance.now() - this._startedAt;
    await this.release();
    const pcm16 = concatPcm16(this.recorded);
    this.recorded = [];
    this._level = 0;
    this._startedAt = null;
    this._state = 'idle';
    return { pcm16, sampleRate: TARGET_SAMPLE_RATE, durationMs };
  }

  /** Releases everything without flushing (unmount). */
  dispose(): void {
    void this.release();
    this.recorded = [];
    this.pending = [];
    this.pendingLength = 0;
    this._state = 'idle';
    this._startedAt = null;
  }

  private async createNode(context: AudioContext): Promise<AudioWorkletNode | ScriptProcessorNode> {
    if (typeof AudioWorkletNode !== 'undefined' && context.audioWorklet) {
      try {
        await context.audioWorklet.addModule(getWorkletUrl());
        const node = new AudioWorkletNode(context, 'codemix-capture', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
        node.port.onmessage = (ev: MessageEvent<Float32Array>) => this.handleBlock(ev.data);
        return node;
      } catch (err) {
        console.warn('AudioWorklet unavailable, falling back to ScriptProcessorNode', err);
      }
    }
    const node = context.createScriptProcessor(4096, 1, 1);
    node.onaudioprocess = (ev) => this.handleBlock(new Float32Array(ev.inputBuffer.getChannelData(0)));
    return node;
  }

  private handleBlock(block: Float32Array): void {
    if (this._state !== 'recording' || !this.resampler) return;
    const level = rms(block);
    // fast attack, slow release, so the meter follows speech but does not flicker
    this._level = level > this._level ? level : this._level * 0.8 + level * 0.2;
    this.opts.onLevel?.(Math.min(1, this._level * 2.5));
    this.pushResampled(this.resampler.push(block));
    this.flushPending(false);
  }

  private pushResampled(samples: Float32Array): void {
    if (samples.length === 0) return;
    this.pending.push(samples);
    this.pendingLength += samples.length;
  }

  private flushPending(all: boolean): void {
    while (this.pendingLength >= this.frameSamples || (all && this.pendingLength > 0)) {
      const take = all ? Math.min(this.frameSamples, this.pendingLength) : this.frameSamples;
      const frame = new Float32Array(take);
      let filled = 0;
      while (filled < take) {
        const head = this.pending[0];
        if (!head) break;
        const need = take - filled;
        if (head.length <= need) {
          frame.set(head, filled);
          filled += head.length;
          this.pending.shift();
        } else {
          frame.set(head.subarray(0, need), filled);
          this.pending[0] = head.subarray(need);
          filled += need;
        }
      }
      this.pendingLength -= filled;
      const pcm16 = floatToPcm16(frame);
      this.recorded.push(pcm16);
      this.opts.onFrame(pcm16);
    }
  }

  private async release(): Promise<void> {
    if (this.node) {
      if ('port' in this.node) this.node.port.onmessage = null;
      else this.node.onaudioprocess = null;
      this.node.disconnect();
      this.node = null;
    }
    this.source?.disconnect();
    this.source = null;
    this.sink?.disconnect();
    this.sink = null;
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop();
      this.stream = null;
    }
    if (this.context) {
      const ctx = this.context;
      this.context = null;
      await ctx.close().catch(() => {});
    }
    this.resampler = null;
    this.pending = [];
    this.pendingLength = 0;
  }
}

function createCaptureContext(): AudioContext {
  try {
    return new AudioContext({ sampleRate: TARGET_SAMPLE_RATE, latencyHint: 'interactive' });
  } catch {
    return new AudioContext({ latencyHint: 'interactive' });
  }
}
