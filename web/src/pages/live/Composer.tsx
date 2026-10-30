import { Mic, MicOff, Send, Square } from 'lucide-react';
import { type FormEvent, type ReactNode, useCallback, useEffect, useRef, useState } from 'react';

import { IconButton } from '@/components/IconButton/IconButton';
import { Kbd } from '@/components/Kbd/Kbd';
import type { Recording } from '@/lib/audio';
import { cx } from '@/lib/cx';
import { formatClock, formatMs } from '@/lib/format';
import type { SocketState } from '@/lib/socket';

import styles from './Composer.module.css';
import { describeMicError } from './systems';
import { isPending, type ThreadTurn } from './turn';
import { useElapsedMs } from './useElapsed';
import { useRecorder } from './useRecorder';

/** The server drops audio past `max_utterance_s` (30 s); stop a little before so the turn still
 * goes through whole. */
export const MAX_UTTERANCE_MS = 29_500;

export interface ComposerNotice {
  tone: 'warn' | 'danger';
  title: string;
  detail?: string;
}

export interface ComposerProps {
  /** The socket is open: turns can go out. */
  connected: boolean;
  /** For the status copy while not connected. */
  socketState: SocketState;
  /** A turn is in flight: the mic and send wait for it. */
  busy: boolean;
  /** The turn the status line walks: the one in flight, or the newest while its reply plays. */
  statusTurn: ThreadTurn | null;
  /** The newest reply is playing (as it streams in, or replayed), so the walk stays on Speaking
   * after the turn's events are all in. */
  speaking: boolean;
  /** The selected system has not loaded its models yet: the first turn takes longer. */
  warmingUp: boolean;
  /** Latency of the last completed turn, for the idle line; `null` before the first. */
  lastLatencyMs: number | null;
  /** Changes with the call (New call): a recording in progress is dropped. */
  callId: string;
  onSendText: (text: string) => boolean;
  onAudioFrame: (pcm16: Int16Array) => void;
  /** A recording finished; returns whether it went out. */
  onSpoken: (recording: Recording) => boolean;
  /** A recording was cancelled with Escape: the host clears what the server buffered. */
  onDiscard: () => void;
  /** Something to toast: the mic was refused, nothing was recorded. */
  onNotify: (notice: ComposerNotice) => void;
  className?: string;
}

type StopReason = 'click' | 'space' | 'limit' | 'ended' | 'cancel';

interface Step {
  id: string;
  label: string;
}

const SPOKEN_STEPS: readonly Step[] = [
  { id: 'listening', label: 'Listening' },
  { id: 'transcribing', label: 'Transcribing' },
  { id: 'thinking', label: 'Thinking' },
  { id: 'speaking', label: 'Speaking' },
];

const TYPED_STEPS: readonly Step[] = [
  { id: 'typed', label: 'Typed' },
  { id: 'thinking', label: 'Thinking' },
  { id: 'speaking', label: 'Speaking' },
];

interface WalkPosition {
  /** Index of the step the turn is on; `steps.length` once everything, playback included, is over. */
  index: number;
  /** The step at `index` has not begun: the one before it is finished and the turn is waiting on
   * this one (the reply text is in, the first audio frame is not). */
  pending: boolean;
}

/** Where the status line is for a turn. Each step turns active on the event that starts it:
 * Transcribing on send, Thinking on `transcript`, Speaking on the first audio frame (between
 * `reply` and that frame the voice is being synthesized, so Speaking shows as pending). */
function walkPosition(turn: ThreadTurn, speaking: boolean): WalkPosition {
  const steps = turn.kind === 'spoken' ? SPOKEN_STEPS : TYPED_STEPS;
  const at = (id: string) => steps.findIndex((s) => s.id === id);
  switch (turn.status) {
    case 'transcribing':
      return { index: at('transcribing'), pending: false };
    case 'thinking':
      return { index: at('thinking'), pending: false };
    case 'synthesizing':
      return { index: at('speaking'), pending: true };
    case 'speaking':
      return { index: at('speaking'), pending: false };
    case 'done':
      return { index: speaking ? at('speaking') : steps.length, pending: false };
    case 'error':
      return { index: -1, pending: false };
  }
}

function isEditable(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON' || tag === 'A' || target.isContentEditable;
}

/** The round mic (click to start and stop; hold Space to talk) with its level ring and elapsed
 * time, a text field (Enter sends) and a send button, and the status line that walks the
 * pipeline stages as the events arrive. */
export function Composer({
  connected,
  socketState,
  busy,
  statusTurn,
  speaking,
  warmingUp,
  lastLatencyMs,
  callId,
  onSendText,
  onAudioFrame,
  onSpoken,
  onDiscard,
  onNotify,
  className,
}: ComposerProps) {
  const [text, setText] = useState('');
  const micRef = useRef<HTMLButtonElement | null>(null);
  const spaceHeld = useRef(false);
  const callIdRef = useRef(callId);
  const finishRef = useRef<(reason: StopReason) => Promise<void>>(async () => undefined);

  const {
    state: micState,
    startedAt,
    start: startMic,
    stop: stopMic,
  } = useRecorder({
    onFrame: onAudioFrame,
    onLevel: (level) => micRef.current?.style.setProperty('--level', level.toFixed(3)),
    onEnded: () => void finishRef.current('ended'),
  });
  const elapsedMs = useElapsedMs(startedAt);
  const unsupported = micState === 'unsupported';
  const recordingActive = micState === 'recording' || micState === 'starting' || micState === 'stopping';

  const finish = useCallback(
    async (reason: StopReason) => {
      micRef.current?.style.setProperty('--level', '0');
      const clip = await stopMic();
      if (reason === 'cancel') {
        onDiscard();
        return;
      }
      if (!clip) {
        onNotify({
          tone: 'warn',
          title: 'Nothing was recorded',
          detail: reason === 'space' ? 'Hold Space while you talk, then release it.' : 'Keep the mic open while you talk, then click it again to send.',
        });
        return;
      }
      if (reason === 'limit') onNotify({ tone: 'warn', title: 'Reached the 30 s limit', detail: 'The utterance was sent as it was.' });
      if (!onSpoken(clip)) onNotify({ tone: 'danger', title: 'Could not send the utterance', detail: 'The connection is not open; try again once it is back.' });
    },
    [stopMic, onDiscard, onNotify, onSpoken],
  );

  useEffect(() => {
    finishRef.current = finish;
  });

  const begin = useCallback(async () => {
    if (busy || !connected || micState !== 'idle') return;
    try {
      await startMic();
    } catch (err) {
      spaceHeld.current = false;
      onNotify({ tone: 'danger', title: 'Microphone unavailable', detail: describeMicError(err) });
    }
  }, [busy, connected, micState, startMic, onNotify]);

  // Hold Space to talk (outside text fields and buttons); Escape drops a recording.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && (micState === 'recording' || micState === 'starting')) {
        e.preventDefault();
        spaceHeld.current = false;
        void finish('cancel');
        return;
      }
      if (e.code !== 'Space' || e.repeat || e.metaKey || e.ctrlKey || e.altKey || isEditable(e.target)) return;
      if (micState !== 'idle') return;
      e.preventDefault();
      spaceHeld.current = true;
      void begin();
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || !spaceHeld.current) return;
      spaceHeld.current = false;
      e.preventDefault();
      void finish('space');
    };
    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('keyup', onKeyUp);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('keyup', onKeyUp);
    };
  }, [micState, begin, finish]);

  // The server stops keeping audio at 30 s; send what we have just before that.
  useEffect(() => {
    if (micState !== 'recording') return;
    const timer = setTimeout(() => void finishRef.current('limit'), MAX_UTTERANCE_MS);
    return () => clearTimeout(timer);
  }, [micState]);

  // A new call drops whatever was being recorded for the old one.
  useEffect(() => {
    if (callIdRef.current === callId) return;
    callIdRef.current = callId;
    spaceHeld.current = false;
    if (micState === 'recording' || micState === 'starting') void finishRef.current('cancel');
  }, [callId, micState]);

  const onMicClick = () => {
    if (micState === 'recording') void finish('click');
    else if (micState === 'idle') void begin();
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const value = text.trim();
    if (!value || busy || !connected) return;
    if (onSendText(value)) setText('');
    else onNotify({ tone: 'danger', title: 'Could not send the turn', detail: 'The connection is not open; try again once it is back.' });
  };

  const canSend = connected && !busy && text.trim().length > 0;

  let status: ReactNode;
  if (!connected) {
    status = (
      <span className={styles.plain}>
        <span className={cx(styles.statusDot, styles.statusWarn, socketState === 'reconnecting' && styles.statusPulse)} aria-hidden="true" />
        {socketState === 'reconnecting' ? 'Reconnecting to the server…' : 'Connecting to the server…'}
      </span>
    );
  } else if (micState === 'starting') {
    status = <span className={styles.plain}>Opening the microphone…</span>;
  } else if (micState === 'recording' || micState === 'stopping') {
    status = <StageWalk steps={SPOKEN_STEPS} active={0} />;
  } else if (statusTurn && (isPending(statusTurn) || (speaking && statusTurn.status === 'done'))) {
    const position = walkPosition(statusTurn, speaking);
    status = <StageWalk steps={statusTurn.kind === 'spoken' ? SPOKEN_STEPS : TYPED_STEPS} active={position.index} pending={position.pending} />;
  } else {
    const ready = lastLatencyMs !== null;
    status = (
      <span className={styles.plain}>
        {ready && (
          <>
            Ready · last turn <span className="mono">{formatMs(lastLatencyMs)}</span> ·{' '}
          </>
        )}
        {unsupported ? (
          <>
            type and press <Kbd>Enter</Kbd>; the mic needs https or localhost
          </>
        ) : ready ? (
          <>
            hold <Kbd>Space</Kbd> to talk
          </>
        ) : (
          <>
            Click the mic or hold <Kbd>Space</Kbd> to talk · type and press <Kbd>Enter</Kbd> for a typed turn
          </>
        )}
        {warmingUp && !ready && <span className={styles.faint}> · the first turn also loads the models</span>}
      </span>
    );
  }

  return (
    <div className={cx(styles.composer, className)}>
      <div className={styles.row}>
        <div className={styles.micWrap}>
          <button
            ref={micRef}
            type="button"
            className={cx(styles.mic, micState === 'recording' && styles.recording, micState === 'starting' && styles.starting)}
            onClick={onMicClick}
            disabled={!recordingActive && (!connected || busy || unsupported)}
            aria-pressed={micState === 'recording'}
            aria-label={micState === 'recording' ? 'Stop and send' : 'Start talking'}
            title={
              unsupported
                ? 'Microphone capture needs a secure origin (https or localhost)'
                : micState === 'recording'
                  ? 'Stop and send (or release Space)'
                  : 'Talk (or hold Space)'
            }
          >
            <span className={styles.ring} aria-hidden="true" />
            {micState === 'recording' ? <Square /> : unsupported ? <MicOff /> : <Mic />}
          </button>
          <span className={cx(styles.elapsed, 'mono', elapsedMs > MAX_UTTERANCE_MS - 5000 && styles.elapsedWarn)}>
            {micState === 'recording' ? formatClock(elapsedMs / 1000) : ''}
          </span>
        </div>
        <form className={styles.form} onSubmit={submit}>
          <input
            type="text"
            className={styles.input}
            value={text}
            onChange={(e) => setText(e.currentTarget.value)}
            placeholder="Type what the caller says…"
            aria-label="Typed caller turn"
            autoComplete="off"
            spellCheck={false}
            disabled={!connected}
          />
          <IconButton type="submit" label="Send" variant="primary" className={styles.send} disabled={!canSend}>
            <Send />
          </IconButton>
        </form>
      </div>
      <div className={styles.status} role="status" aria-live="polite">
        {status}
      </div>
    </div>
  );
}

type StepState = 'done' | 'active' | 'pending' | 'todo';

/** The stages of a turn as a row of steps: done, the active one (pulsing), still to come. With
 * `pending` the step at `active` is next but has not begun (hollow dot, no ellipsis): the ones
 * before it are finished and the turn is waiting on the event that starts it. */
function StageWalk({ steps, active, pending = false }: { steps: readonly Step[]; active: number; pending?: boolean }) {
  return (
    <ol className={styles.walk} aria-label="Turn progress">
      {steps.map((step, i) => {
        const state: StepState = i < active ? 'done' : i === active ? (pending ? 'pending' : 'active') : 'todo';
        return (
          <li key={step.id} className={cx(styles.step, styles[`step-${state}`])} aria-current={state === 'active' || state === 'pending' ? 'step' : undefined}>
            <span className={styles.stepDot} aria-hidden="true" />
            {step.label}
            {state === 'active' && '…'}
          </li>
        );
      })}
    </ol>
  );
}
