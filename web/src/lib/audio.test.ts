import { afterEach, describe, expect, it, vi } from 'vitest';

import { asAudioContext, FakeAudioContext } from '@/test/fakeAudioContext';

import { computeWaveform, decodeWav, encodeWavBytes, floatTo16kPcm16, floatToPcm16, pcm16ToFloat, resample, resampledLength, Resampler, StreamingPlayer } from './audio';

function ascii(bytes: Uint8Array, offset: number, length: number): string {
  return String.fromCharCode(...bytes.subarray(offset, offset + length));
}

describe('resampling', () => {
  it('produces 16 kHz worth of samples from 48 kHz and 44.1 kHz input', () => {
    expect(floatTo16kPcm16(new Float32Array(48000), 48000)).toHaveLength(16000);
    expect(floatTo16kPcm16(new Float32Array(44100), 44100)).toHaveLength(16000);
    expect(resampledLength(12000, 48000)).toBe(4000);
    expect(floatTo16kPcm16(new Float32Array(1600), 16000)).toHaveLength(1600);
  });

  it('keeps a constant signal constant and clamps to PCM16', () => {
    const input = new Float32Array(4800).fill(0.5);
    const out = floatTo16kPcm16(input, 48000);
    expect(out).toHaveLength(1600);
    expect(out[0]).toBe(16384);
    expect(out[out.length - 1]).toBe(16384);
    expect(Array.from(floatToPcm16(new Float32Array([2, -2, 0])))).toEqual([32767, -32768, 0]);
  });

  it('upsamples by interpolation', () => {
    const out = resample(new Float32Array([0, 1]), 8000, 16000);
    expect(out).toHaveLength(4);
    expect(out[0]).toBeCloseTo(0);
    expect(out[1]).toBeCloseTo(0.5);
    expect(out[2]).toBeCloseTo(1);
  });

  it('streams in blocks with the same total length as one-shot', () => {
    const r = new Resampler(44100, 16000);
    let total = 0;
    for (let i = 0; i < 10; i++) total += r.push(new Float32Array(4410)).length;
    total += r.flush().length;
    expect(total).toBe(16000);
  });

  it('round-trips pcm16 <-> float', () => {
    const pcm = new Int16Array([0, 16384, -32768, 32767]);
    const back = floatToPcm16(pcm16ToFloat(pcm));
    expect(Array.from(back)).toEqual([0, 16384, -32768, 32767]);
  });
});

describe('encodeWavBytes', () => {
  it('writes a 44-byte mono PCM header', () => {
    const pcm = new Int16Array([1, -1, 1000]);
    const bytes = encodeWavBytes(pcm, 16000);
    const view = new DataView(bytes.buffer);

    expect(bytes).toHaveLength(44 + 6);
    expect(ascii(bytes, 0, 4)).toBe('RIFF');
    expect(view.getUint32(4, true)).toBe(36 + 6);
    expect(ascii(bytes, 8, 4)).toBe('WAVE');
    expect(ascii(bytes, 12, 4)).toBe('fmt ');
    expect(view.getUint32(16, true)).toBe(16);
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint32(28, true)).toBe(32000); // byte rate
    expect(view.getUint16(32, true)).toBe(2); // block align
    expect(view.getUint16(34, true)).toBe(16); // bits
    expect(ascii(bytes, 36, 4)).toBe('data');
    expect(view.getUint32(40, true)).toBe(6);
    expect(view.getInt16(44, true)).toBe(1);
    expect(view.getInt16(46, true)).toBe(-1);
    expect(view.getInt16(48, true)).toBe(1000);
  });

  it('decodes what it encodes', () => {
    const pcm = new Int16Array([5, -5, 300, -300]);
    const decoded = decodeWav(encodeWavBytes(pcm, 24000).buffer);
    expect(decoded.sampleRate).toBe(24000);
    expect(Array.from(decoded.pcm16)).toEqual([5, -5, 300, -300]);
    expect(() => decodeWav(new ArrayBuffer(10))).toThrow('not a WAV file');
  });
});

describe('computeWaveform', () => {
  it('normalises bar levels to the loudest bar', () => {
    const samples = new Float32Array(100);
    for (let i = 50; i < 100; i++) samples[i] = 0.5;
    const bars = computeWaveform(samples, 4);
    expect(bars).toHaveLength(4);
    expect(bars[0]).toBe(0);
    expect(bars[1]).toBe(0);
    expect(bars[2]).toBeCloseTo(1);
    expect(bars[3]).toBeCloseTo(1);
    expect(computeWaveform(new Float32Array(0), 3)).toEqual([0, 0, 0]);
  });
});

describe('StreamingPlayer', () => {
  const RATE = 16_000;
  /** 250 ms of PCM16 at 16 kHz, the server's frame size. */
  const frame = () => new Int16Array(RATE / 4);

  function makePlayer(ctx: FakeAudioContext, options: { lead?: number } = {}) {
    const onProgress = vi.fn<(played: number, queued: number) => void>();
    const onDone = vi.fn();
    const onStateChange = vi.fn<(state: string) => void>();
    const player = new StreamingPlayer({ context: asAudioContext(ctx), leadSeconds: options.lead ?? 0.02, onProgress, onDone, onStateChange });
    return { player, onProgress, onDone, onStateChange };
  }

  afterEach(() => {
    vi.useRealTimers();
  });

  it('schedules frames back to back when they arrive before their slot', () => {
    const ctx = new FakeAudioContext();
    ctx.currentTime = 1;
    const { player, onProgress } = makePlayer(ctx);
    player.start(RATE);
    expect(player.state).toBe('playing');

    expect(player.enqueue(frame())).toBe(true);
    ctx.currentTime = 1.01; // the next two land while the first is still playing
    expect(player.enqueue(frame())).toBe(true);
    expect(player.enqueue(frame())).toBe(true);

    const starts = ctx.sources.map((s) => s.startedAt ?? Number.NaN);
    expect(starts).toHaveLength(3);
    expect(starts[0]).toBeCloseTo(1.02, 6);
    expect(starts[1]).toBeCloseTo(1.27, 6);
    expect(starts[2]).toBeCloseTo(1.52, 6);
    expect(ctx.sources.every((s) => s.buffer !== null && s.connect.mock.calls.length === 1)).toBe(true);
    expect(player.queued).toBeCloseTo(0.75);
    expect(player.gaps).toEqual({ count: 0, seconds: 0 });
    expect(onProgress).toHaveBeenLastCalledWith(0, 0.75);
    expect(player.enqueue(new Int16Array(0))).toBe(false);
  });

  it('starts a frame that arrives after its slot right away: a gap, never a drop or a reorder', () => {
    const ctx = new FakeAudioContext();
    ctx.currentTime = 1;
    const { player } = makePlayer(ctx, { lead: 0 });
    player.start(RATE);
    player.enqueue(frame());
    player.enqueue(frame()); // queue runs out at 1.5

    ctx.currentTime = 2; // synthesis was slower than real time: the next sentence is late
    player.enqueue(frame());
    ctx.currentTime = 2.001;
    player.enqueue(frame());

    expect(ctx.sources.map((s) => s.startedAt)).toEqual([1, 1.25, 2, 2.25]);
    expect(ctx.sources.some((s) => s.stopped)).toBe(false);
    expect(player.gaps.count).toBe(1);
    expect(player.gaps.seconds).toBeCloseTo(0.5);
    expect(player.queued).toBeCloseTo(1);
  });

  it('reports played seconds without the gaps, on the progress tick', () => {
    vi.useFakeTimers();
    const ctx = new FakeAudioContext();
    ctx.currentTime = 1;
    const { player, onProgress } = makePlayer(ctx, { lead: 0 });
    player.start(RATE);
    player.enqueue(frame());
    ctx.currentTime = 2; // late second frame: 0.75 s of silence in between
    player.enqueue(frame());

    ctx.currentTime = 2.1;
    vi.advanceTimersByTime(100);
    const [played, queued] = onProgress.mock.lastCall ?? [];
    expect(played).toBeCloseTo(0.35); // all of the first frame, 0.1 s of the second
    expect(queued).toBeCloseTo(0.5);
    expect(player.played).toBeCloseTo(0.35);
  });

  it('is done when end() was called and the last frame has played', () => {
    const ctx = new FakeAudioContext();
    const { player, onDone, onStateChange } = makePlayer(ctx);
    player.start(RATE);
    player.enqueue(frame());
    player.enqueue(frame());
    player.end();
    expect(onDone).not.toHaveBeenCalled();
    expect(player.enqueue(frame())).toBe(false); // nothing after audio_end

    const [first, second] = ctx.sources;
    first?.finish();
    expect(onDone).not.toHaveBeenCalled();
    ctx.currentTime = 1;
    second?.finish();
    expect(onDone).toHaveBeenCalledTimes(1);
    expect(player.state).toBe('done');
    expect(player.played).toBeCloseTo(player.queued);
    expect(onStateChange.mock.calls.map((c) => c[0])).toEqual(['playing', 'done']);
  });

  it('is done at once when end() finds nothing left to play', () => {
    const ctx = new FakeAudioContext();
    const { player, onDone } = makePlayer(ctx);
    player.start(RATE);
    player.enqueue(frame());
    ctx.sources[0]?.finish(); // the only frame played out before audio_end
    expect(onDone).not.toHaveBeenCalled();
    player.end();
    expect(onDone).toHaveBeenCalledTimes(1);

    const empty = makePlayer(new FakeAudioContext());
    empty.player.start(RATE);
    empty.player.end();
    expect(empty.onDone).toHaveBeenCalledTimes(1);
  });

  it('stop() cancels what is queued without reporting done', () => {
    vi.useFakeTimers();
    const ctx = new FakeAudioContext();
    const { player, onDone, onProgress } = makePlayer(ctx);
    player.start(RATE);
    player.enqueue(frame());
    player.enqueue(frame());
    player.stop();

    expect(ctx.sources.every((s) => s.stopped && s.disconnect.mock.calls.length === 1)).toBe(true);
    expect(onDone).not.toHaveBeenCalled();
    expect(player.state).toBe('idle');
    expect(player.queued).toBe(0);
    expect(player.enqueue(frame())).toBe(false);
    const calls = onProgress.mock.calls.length;
    vi.advanceTimersByTime(1000);
    expect(onProgress.mock.calls.length).toBe(calls); // the ticker is gone
    ctx.sources[0]?.finish(); // a straggling onended is ignored
    expect(onDone).not.toHaveBeenCalled();
  });

  it('reports blocked when the autoplay policy keeps the context suspended, and resumes on a gesture', async () => {
    vi.useFakeTimers();
    const ctx = new FakeAudioContext();
    ctx.state = 'suspended';
    ctx.allowResume = false;
    const { player, onStateChange } = makePlayer(ctx);
    player.start(RATE);
    player.enqueue(frame());
    expect(ctx.resumeCalls).toBe(1);
    expect(player.state).toBe('playing'); // not yet: the context gets a moment

    vi.advanceTimersByTime(250);
    expect(player.state).toBe('blocked');
    expect(player.blocked).toBe(true);
    expect(ctx.sources[0]?.startedAt).toBeCloseTo(0.02, 6); // queued anyway, from the top

    // the user interacts with the page: the next gesture retries resume()
    ctx.allowResume = true;
    document.dispatchEvent(new Event('pointerdown'));
    expect(ctx.resumeCalls).toBe(2);
    expect(player.state).toBe('playing');
    expect(onStateChange.mock.calls.map((c) => c[0])).toEqual(['playing', 'blocked', 'playing']);

    // once running, gestures are no longer watched
    document.dispatchEvent(new Event('pointerdown'));
    expect(ctx.resumeCalls).toBe(2);
  });

  it('resume() from a click releases a blocked stream', async () => {
    vi.useFakeTimers();
    const ctx = new FakeAudioContext();
    ctx.state = 'suspended';
    ctx.allowResume = false;
    const { player } = makePlayer(ctx);
    player.start(RATE);
    vi.advanceTimersByTime(250);
    expect(player.state).toBe('blocked');

    ctx.allowResume = true;
    await player.resume();
    expect(player.state).toBe('playing');
  });

  it('does not flash blocked when the context resumes in time', () => {
    vi.useFakeTimers();
    const ctx = new FakeAudioContext();
    ctx.state = 'suspended';
    const { player, onStateChange } = makePlayer(ctx);
    player.start(RATE); // resume() is allowed and runs the context at once
    vi.advanceTimersByTime(500);
    expect(player.state).toBe('playing');
    expect(onStateChange.mock.calls.map((c) => c[0])).toEqual(['playing']);
  });
});
