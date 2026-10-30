/** Plays each reply as it streams in. The server synthesizes a sentence at a time and sends its
 * frames as it completes (lib/socket.ts, "Event order per turn"), so the caller hears the first
 * sentence while the rest is still being made; this hook feeds those frames to a
 * `StreamingPlayer` (lib/audio.ts) and reports which turn is being spoken, how far along it is,
 * and whether the browser refused to start the audio (autoplay policy), in which case the agent
 * card offers "Tap to play" and calls `resume()` from that click.
 *
 * One call per page, next to `useLiveCall`: the turn in flight when `audio_start` arrives is the
 * one the audio belongs to. Playback stops on a server error, a dropped connection, New call and
 * unmount. In a browser without an `AudioContext` nothing plays here; the thread falls back to
 * the whole-clip player at `audio_end`. */

import { useCallback, useEffect, useRef, useState } from 'react';

import { StreamingPlayer } from '@/lib/audio';
import type { VoiceSocket } from '@/lib/socket';

/** `playing` from `audio_start` until the last frame has played (also while waiting for the next
 * sentence); `blocked` while the autoplay policy holds the audio back; `idle` otherwise. */
export type ReplyPlaybackState = 'idle' | 'playing' | 'blocked';

export interface ReplyPlayback {
  /** The turn whose reply is streaming or playing; `null` before the first reply. */
  turnId: string | null;
  state: ReplyPlaybackState;
  /** Seconds played so far (gaps between sentences excluded). */
  playedSeconds: number;
  /** Seconds received so far; grows until `audio_end`. */
  queuedSeconds: number;
  /** This browser can play as frames arrive. `false` (no `AudioContext`): the thread auto-plays
   * the assembled clip instead. */
  supported: boolean;
  /** From a click while `blocked`: resumes the audio, which then plays from the top. */
  resume: () => void;
  /** Cancels playback (New call, the listener took over with the scrubbable player). */
  stop: () => void;
}

interface Snapshot {
  turnId: string | null;
  state: ReplyPlaybackState;
  playedSeconds: number;
  queuedSeconds: number;
}

const IDLE: Snapshot = { turnId: null, state: 'idle', playedSeconds: 0, queuedSeconds: 0 };

/** Tenths of a second: the strip shows a clock, so finer progress is noise and re-renders. */
function tenths(seconds: number): number {
  return Math.round(seconds * 10) / 10;
}

export function useReplyPlayback(socket: VoiceSocket, pendingTurnId: string | null): ReplyPlayback {
  const supported = StreamingPlayer.supported;
  const [snapshot, setSnapshot] = useState<Snapshot>(IDLE);
  const playerRef = useRef<StreamingPlayer | null>(null);
  const pendingRef = useRef(pendingTurnId);

  useEffect(() => {
    pendingRef.current = pendingTurnId;
  }, [pendingTurnId]);

  useEffect(() => {
    if (!supported) return;
    const player = new StreamingPlayer({
      onProgress: (played, queued) => {
        const playedSeconds = tenths(played);
        const queuedSeconds = tenths(queued);
        setSnapshot((s) => (s.playedSeconds === playedSeconds && s.queuedSeconds === queuedSeconds ? s : { ...s, playedSeconds, queuedSeconds }));
      },
      onStateChange: (state) => {
        const next: ReplyPlaybackState = state === 'playing' ? 'playing' : state === 'blocked' ? 'blocked' : 'idle';
        setSnapshot((s) => (s.state === next ? s : { ...s, state: next }));
      },
      onDone: () => setSnapshot((s) => ({ ...s, state: 'idle', playedSeconds: s.queuedSeconds })),
    });
    playerRef.current = player;
    const offs = [
      socket.on('audio_start', ({ sample_rate }) => {
        player.start(sample_rate);
        setSnapshot({ turnId: pendingRef.current, state: player.blocked ? 'blocked' : 'playing', playedSeconds: 0, queuedSeconds: 0 });
      }),
      socket.on('audio_frame', (pcm16) => {
        player.enqueue(pcm16);
      }),
      socket.on('audio_end', () => {
        // Still blocked with the whole reply in: the clip player that appears now is the
        // affordance, so drop the queue rather than start it under the next unrelated click.
        if (player.blocked) player.stop();
        else player.end();
      }),
      socket.on('error', () => player.stop()),
      socket.on('close', () => player.stop()),
    ];
    return () => {
      for (const off of offs) off();
      player.stop();
      playerRef.current = null;
    };
  }, [socket, supported]);

  const resume = useCallback(() => {
    void playerRef.current?.resume();
  }, []);

  const stop = useCallback(() => {
    playerRef.current?.stop();
    setSnapshot(IDLE);
  }, []);

  return { ...snapshot, supported, resume, stop };
}
