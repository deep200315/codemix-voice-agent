/** Microphone capture for the composer, on top of `Recorder` (lib/audio.ts). One hook call owns
 * at most one recording, serialises start and stop so a quick tap cannot leave the device
 * open, and reports the level through a callback instead of state (the composer paints it on
 * a CSS variable, a few times per frame is too often to re-render). */

import { useCallback, useEffect, useRef, useState } from 'react';

import { Recorder, type Recording } from '@/lib/audio';

/** `unsupported` when the browser has no `getUserMedia` or `AudioContext`: plain-http origins
 * other than localhost, or an old browser. */
export type MicState = 'unsupported' | 'idle' | 'starting' | 'recording' | 'stopping';

export interface UseRecorderOptions {
  /** 16 kHz PCM16, every 250 ms while recording. */
  onFrame: (pcm16: Int16Array) => void;
  /** Smoothed input level in [0, 1], a few times per frame. */
  onLevel?: (level: number) => void;
  /** The device disappeared mid-recording (unplugged, permission revoked). */
  onEnded?: () => void;
}

export interface MicController {
  state: MicState;
  /** `performance.now()` when the current recording began. */
  startedAt: number | null;
  /** Asks for the microphone and starts; rejects when the browser refuses. */
  start: () => Promise<void>;
  /** Stops, releases the device and returns the clip; `null` when nothing was captured. */
  stop: () => Promise<Recording | null>;
}

export function useRecorder({ onFrame, onLevel, onEnded }: UseRecorderOptions): MicController {
  const [state, setState] = useState<MicState>(() => (Recorder.supported ? 'idle' : 'unsupported'));
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const recorderRef = useRef<Recorder | null>(null);
  const startingRef = useRef<Promise<void> | null>(null);
  const handlers = useRef({ onFrame, onLevel, onEnded });

  useEffect(() => {
    handlers.current = { onFrame, onLevel, onEnded };
  });

  const stop = useCallback(async (): Promise<Recording | null> => {
    const recorder = recorderRef.current;
    if (!recorder) return null;
    recorderRef.current = null;
    setState('stopping');
    try {
      // A stop that lands while the mic is still being opened waits for it, then releases it.
      if (startingRef.current) await startingRef.current.catch(() => undefined);
      const recording = await recorder.stop();
      return recording.pcm16.length ? recording : null;
    } finally {
      setStartedAt(null);
      setState(Recorder.supported ? 'idle' : 'unsupported');
    }
  }, []);

  const start = useCallback(async (): Promise<void> => {
    if (recorderRef.current || !Recorder.supported) return;
    const recorder = new Recorder({
      onFrame: (pcm16) => handlers.current.onFrame(pcm16),
      onLevel: (level) => handlers.current.onLevel?.(level),
      onEnded: () => handlers.current.onEnded?.(),
    });
    recorderRef.current = recorder;
    setState('starting');
    const starting = recorder.start();
    startingRef.current = starting;
    try {
      await starting;
    } catch (err) {
      if (recorderRef.current === recorder) {
        recorderRef.current = null;
        setState('idle');
      }
      throw err;
    } finally {
      if (startingRef.current === starting) startingRef.current = null;
    }
    if (recorderRef.current !== recorder) return; // stopped while opening: `stop` finishes it
    setStartedAt(recorder.startedAt);
    setState('recording');
  }, []);

  // Unmount releases the device without flushing a frame.
  useEffect(
    () => () => {
      recorderRef.current?.dispose();
      recorderRef.current = null;
    },
    [],
  );

  return { state, startedAt, start, stop };
}
