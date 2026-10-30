import { describe, expect, it } from 'vitest';

import { computeWaveform, decodeWav, encodeWavBytes, floatTo16kPcm16, floatToPcm16, pcm16ToFloat, resample, resampledLength, Resampler } from './audio';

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
