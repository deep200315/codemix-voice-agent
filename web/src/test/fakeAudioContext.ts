/** A Web Audio double for the playback tests (jsdom has no `AudioContext`). It records what the
 * player schedules; the test moves `currentTime`, flips the autoplay policy with `allowResume`
 * and finishes frames by hand with `FakeBufferSource.finish()`. Cast it with `asAudioContext`. */

import { vi } from 'vitest';

export class FakeBufferSource {
  buffer: FakeAudioBuffer | null = null;
  onended: (() => void) | null = null;
  /** Context time passed to `start`, `null` until started. */
  startedAt: number | null = null;
  stopped = false;
  connect = vi.fn();
  disconnect = vi.fn();

  start(when = 0): void {
    this.startedAt = when;
  }

  stop(): void {
    this.stopped = true;
  }

  /** The engine finished this frame. */
  finish(): void {
    this.onended?.();
  }
}

export class FakeAudioBuffer {
  readonly copyToChannel = vi.fn();

  constructor(
    readonly length: number,
    readonly sampleRate: number,
  ) {}

  get duration(): number {
    return this.length / this.sampleRate;
  }
}

export class FakeAudioContext extends EventTarget {
  state: AudioContextState = 'running';
  currentTime = 0;
  readonly destination = {};
  readonly sources: FakeBufferSource[] = [];
  resumeCalls = 0;
  /** `false` plays the autoplay policy: `resume()` stays pending and the context suspended. */
  allowResume = true;

  createBuffer(_channels: number, length: number, sampleRate: number): FakeAudioBuffer {
    return new FakeAudioBuffer(length, sampleRate);
  }

  createBufferSource(): FakeBufferSource {
    const source = new FakeBufferSource();
    this.sources.push(source);
    return source;
  }

  resume(): Promise<void> {
    this.resumeCalls += 1;
    if (!this.allowResume) return new Promise<void>(() => undefined);
    if (this.state === 'suspended') {
      this.state = 'running';
      this.dispatchEvent(new Event('statechange'));
    }
    return Promise.resolve();
  }

  close(): Promise<void> {
    this.state = 'closed';
    this.dispatchEvent(new Event('statechange'));
    return Promise.resolve();
  }
}

export function asAudioContext(fake: FakeAudioContext): AudioContext {
  return fake as unknown as AudioContext;
}
