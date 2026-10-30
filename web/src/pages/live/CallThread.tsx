import { CircleAlert, RotateCcw, User } from 'lucide-react';
import { forwardRef, memo, type ReactNode, useCallback, useEffect, useRef, useState } from 'react';

import { AudioPlayer } from '@/components/AudioPlayer/AudioPlayer';
import { Button } from '@/components/Button/Button';
import { Chip } from '@/components/Chip/Chip';
import { ACTION_LABELS, ACTION_TONES, EMOTION_COLORS, EMOTION_LABELS, type Tone, TOTAL_BUDGET_MS } from '@/lib/colors';
import { cx } from '@/lib/cx';
import { formatFixed, formatMs, formatNumber, formatTime } from '@/lib/format';

import styles from './CallThread.module.css';
import { CitationChip } from './CitationChip';
import { ReplyStream } from './ReplyStream';
import { callerAudioMs, callerText, errorTitle, LOW_CONFIDENCE, type ThreadTurn, type TurnStatus } from './turn';
import type { ReplyPlayback } from './useReplyPlayback';

export interface CallThreadProps {
  /** The call's turns in order; see `ThreadTurn` in ./turn.ts (`turnFromRecord` builds one
   * from a logged `TrafficRecord`). */
  turns: readonly ThreadTurn[];
  /** The turn the inspector shows; it gets the selected rail and `aria-current`. */
  selectedId?: string | null;
  /** Click or keyboard pick of a turn (the whole block and its `#n` chip). Without it, turns
   * are not selectable. */
  onSelect?: (id: string) => void;
  /** System name for citation lookups (`/v1/kb?ids=&config=`); the server default when unset. */
  config?: string;
  /** Auto-play the newest turn's clip player as soon as its audio is whole. The live page only
   * sets it when the reply could not be played as it streamed (no `AudioContext`); a turn whose
   * reply did stream never auto-plays the clip again. */
  autoPlayLatest?: boolean;
  /** The reply being played as it streams in (the live page's `useReplyPlayback`): its turn
   * shows the animated bars and the played / received time instead of the clip player until
   * `audio_end`, and "Tap to play" when the browser's autoplay policy blocked the audio. */
  playback?: ReplyPlayback | null;
  /** Playback of any reply started or stopped, by turn (the live page's "speaking" status). */
  onPlaybackChange?: (turnId: string, playing: boolean) => void;
  /** Re-send a typed turn that failed; shown as a Retry button on the error row. */
  onRetry?: (turn: ThreadTurn) => void;
  /** Rendered after the turns: notices, the reconnect row. */
  footer?: ReactNode;
  /** Scroll the newest turn into view as turns arrive and complete (default true). Turn it off
   * on a page that scrolls as a whole, like the call detail. */
  pinToNewest?: boolean;
  /** The agent's display name (default "Priya"). */
  agentName?: string;
  className?: string;
}

const PENDING_LABELS: Record<TurnStatus, string> = {
  transcribing: 'Transcribing…',
  thinking: 'Thinking…',
  synthesizing: 'Synthesizing…',
  speaking: 'Speaking…',
  done: '',
  error: '',
};

/** `table[key]`, or the key itself for a value the console does not know yet. */
function labelOf(table: Record<string, string>, key: string): string {
  return table[key] ?? key;
}

/** The conversation: caller and agent messages per turn, with chips, players and inline error
 * rows. `aria-live="polite"` so new turns and replies are announced. Plain data in, no socket:
 * the live page and the call detail page both render it. */
export function CallThread({
  turns,
  selectedId,
  onSelect,
  config,
  autoPlayLatest = false,
  playback = null,
  onPlaybackChange,
  onRetry,
  footer,
  pinToNewest = true,
  agentName = 'Priya',
  className,
}: CallThreadProps) {
  const [playingId, setPlayingId] = useState<string | null>(null);
  const lastRef = useRef<HTMLElement | null>(null);
  const newest = turns[turns.length - 1];
  const newestId = newest?.id ?? null;
  const newestStatus = newest?.status;
  const newestHasAudio = Boolean(newest?.replyAudio);

  // Pin to the newest turn as it arrives, grows and gets its reply.
  useEffect(() => {
    if (!pinToNewest || !newestId) return;
    const el = lastRef.current;
    if (!el || typeof el.scrollIntoView !== 'function') return;
    const reduce = typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    el.scrollIntoView({ block: 'end', behavior: reduce ? 'auto' : 'smooth' });
  }, [pinToNewest, newestId, newestStatus, newestHasAudio]);

  const handlePlayback = useCallback(
    (turnId: string, playing: boolean) => {
      setPlayingId((current) => (playing ? turnId : current === turnId ? null : current));
      onPlaybackChange?.(turnId, playing);
    },
    [onPlaybackChange],
  );

  return (
    <div className={cx(styles.thread, className)} role="log" aria-live="polite" aria-relevant="additions text" aria-label="Call transcript">
      {turns.map((turn, i) => (
        <TurnBlock
          key={turn.id}
          ref={i === turns.length - 1 ? lastRef : undefined}
          turn={turn}
          selected={selectedId === turn.id}
          onSelect={onSelect}
          config={config}
          autoPlay={autoPlayLatest && turn.id === newestId}
          streaming={playback && playback.turnId === turn.id ? playback : null}
          playing={playingId === turn.id}
          onPlayback={handlePlayback}
          onRetry={onRetry}
          agentName={agentName}
        />
      ))}
      {footer}
    </div>
  );
}

interface TurnBlockProps {
  turn: ThreadTurn;
  selected: boolean;
  onSelect?: (id: string) => void;
  config?: string;
  autoPlay: boolean;
  /** This turn's reply is (or was) played as it streamed. */
  streaming: ReplyPlayback | null;
  /** The clip player is playing this turn's reply. */
  playing: boolean;
  onPlayback: (turnId: string, playing: boolean) => void;
  onRetry?: (turn: ThreadTurn) => void;
  agentName: string;
}

// Memoised: the streaming turn re-renders a few times a second with its progress; the others
// keep their props and skip.
const TurnBlock = memo(
  forwardRef<HTMLElement, TurnBlockProps>(function TurnBlock({ turn, selected, onSelect, config, autoPlay, streaming, playing, onPlayback, onRetry, agentName }, ref) {
    const selectable = onSelect !== undefined;
    const select = () => onSelect?.(turn.id);
    return (
      <article
        ref={ref}
        className={cx(styles.turn, selectable && styles.selectable, selected && styles.selected)}
        aria-label={`Turn ${turn.index}`}
        aria-current={selected ? 'true' : undefined}
        onClick={selectable ? select : undefined}
      >
        <CallerMessage turn={turn} selectable={selectable} selected={selected} onSelect={select} />
        <AgentMessage turn={turn} config={config} autoPlay={autoPlay} streaming={streaming} playing={playing} onPlayback={onPlayback} onRetry={onRetry} agentName={agentName} />
      </article>
    );
  }),
);

function CallerMessage({ turn, selectable, selected, onSelect }: { turn: ThreadTurn; selectable: boolean; selected: boolean; onSelect: () => void }) {
  const text = callerText(turn);
  const audioMs = callerAudioMs(turn);
  const confidence = turn.transcript?.confidence;
  const lowConfidence = turn.kind === 'spoken' && confidence !== undefined && confidence < LOW_CONFIDENCE;
  return (
    <div className={styles.message}>
      <div className={styles.head}>
        <span className={cx(styles.avatar, styles.callerAvatar)} aria-hidden="true">
          <User />
        </span>
        <span className={styles.speaker}>You</span>
        <time className={cx(styles.time, 'mono')} dateTime={Number.isFinite(turn.at) ? new Date(turn.at).toISOString() : undefined}>
          {formatTime(turn.at, true)}
        </time>
        <span className={styles.spacer} />
        {selectable ? (
          <Chip
            size="sm"
            mono
            selected={selected}
            aria-label={`Inspect turn ${turn.index}`}
            title="Inspect this turn"
            onClick={(e) => {
              e.stopPropagation();
              onSelect();
            }}
          >
            #{turn.index}
          </Chip>
        ) : (
          <span className={cx(styles.index, 'mono')}>#{turn.index}</span>
        )}
      </div>
      <div className={styles.body}>
        {text ? (
          <p className={styles.text}>{text}</p>
        ) : turn.transcript === null ? (
          <p className={cx(styles.text, styles.quiet)}>No speech was detected in the recording.</p>
        ) : (
          <p className={cx(styles.text, styles.quiet)}>Transcribing…</p>
        )}
        <div className={cx(styles.meta, 'mono')}>
          {turn.kind === 'typed' ? (
            'typed'
          ) : (
            <>
              spoken
              {confidence !== undefined && (
                <>
                  {' · conf '}
                  <span className={lowConfidence ? styles.warn : undefined} title={lowConfidence ? `Below the ${LOW_CONFIDENCE} confidence threshold` : 'ASR confidence'}>
                    {formatFixed(confidence, 2)}
                    {lowConfidence && ' low'}
                  </span>
                </>
              )}
              {audioMs !== null && ` · ${formatMs(audioMs)}`}
            </>
          )}
        </div>
        {turn.callerAudio && (
          <AudioPlayer compact src={turn.callerAudio} label="Play your recording" durationHint={audioMs ? audioMs / 1000 : undefined} className={styles.callerPlayer} />
        )}
      </div>
    </div>
  );
}

function AgentMessage({
  turn,
  config,
  autoPlay,
  streaming,
  playing,
  onPlayback,
  onRetry,
  agentName,
}: {
  turn: ThreadTurn;
  config?: string;
  autoPlay: boolean;
  streaming: ReplyPlayback | null;
  playing: boolean;
  onPlayback: (turnId: string, playing: boolean) => void;
  onRetry?: (turn: ThreadTurn) => void;
  agentName: string;
}) {
  const { reply, trace } = turn;
  const latency = trace?.total_ms;
  const overBudget = latency !== undefined && latency > TOTAL_BUDGET_MS;
  const receiving = turn.status === 'speaking';
  // The player is live from audio_start, but the card speaks only from the first frame: until
  // then the turn is still `synthesizing` and the row says so.
  const streamActive = streaming !== null && streaming.state !== 'idle' && turn.status !== 'synthesizing';
  const blocked = streamActive && streaming.state === 'blocked';
  // The agent is speaking: frames are coming in or being played, or the clip is replaying.
  const speaking = !blocked && (playing || (streamActive && streaming.state === 'playing') || receiving);
  return (
    <div className={cx(styles.message, styles.agentMessage)}>
      <div className={styles.head}>
        <span className={cx(styles.avatar, styles.agentAvatar, 'display')} aria-hidden="true">
          {agentName.charAt(0)}
        </span>
        <span className={styles.speaker}>{agentName}</span>
        {speaking && (
          <span className={styles.speakBars} role="img" aria-label="Speaking">
            <i />
            <i />
            <i />
          </span>
        )}
        <span className={styles.spacer} />
        {latency !== undefined && (
          <span
            className={cx(styles.latency, 'mono', overBudget && styles.warn)}
            title={`Turn latency${overBudget ? ', over' : ', within'} the ${formatNumber(TOTAL_BUDGET_MS, 0)} ms budget`}
          >
            {formatMs(latency)}
          </span>
        )}
      </div>
      <div className={styles.body}>
        {turn.status === 'error' && turn.error ? (
          <ErrorRow turn={turn} onRetry={onRetry} />
        ) : reply ? (
          <p className={styles.text}>{reply.text}</p>
        ) : (
          <Pending label={PENDING_LABELS[turn.status]} />
        )}
        {reply && (
          <div className={styles.chips}>
            <Chip size="sm" dot={(EMOTION_COLORS as Record<string, string>)[reply.emotion] ?? 'var(--text-faint)'}>
              {labelOf(EMOTION_LABELS, reply.emotion)}
            </Chip>
            <Chip size="sm" tone={(ACTION_TONES as Record<string, Tone>)[reply.action] ?? 'neutral'}>
              {labelOf(ACTION_LABELS, reply.action)}
            </Chip>
            {reply.citations.map((id, i) => (
              <CitationChip key={`${id}-${i}`} id={id} config={config} />
            ))}
          </div>
        )}
        {turn.replyAudio ? (
          // The clip is whole (audio_end). The stream may still be speaking its tail; pressing
          // play here takes over from it.
          <AudioPlayer
            src={turn.replyAudio}
            autoPlay={autoPlay && streaming === null}
            label="Play the reply"
            className={styles.replyPlayer}
            onPlay={() => {
              if (streaming && streaming.state !== 'idle') streaming.stop();
              onPlayback(turn.id, true);
            }}
            onPause={() => onPlayback(turn.id, false)}
            onEnded={() => onPlayback(turn.id, false)}
          />
        ) : reply && (receiving || streamActive) ? (
          <ReplyStream playback={streaming} receiving={receiving} className={styles.replyPlayer} />
        ) : reply && turn.status === 'synthesizing' ? (
          <Pending label="Synthesizing the voice…" small />
        ) : reply && turn.status === 'done' ? (
          <span className={cx(styles.noAudio, 'mono')}>no reply audio</span>
        ) : null}
      </div>
    </div>
  );
}

function Pending({ label, small = false }: { label: string; small?: boolean }) {
  return (
    <div className={cx(styles.pending, small && styles.pendingSmall)}>
      <span className={styles.dots} aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
      <span>{label}</span>
    </div>
  );
}

function ErrorRow({ turn, onRetry }: { turn: ThreadTurn; onRetry?: (turn: ThreadTurn) => void }) {
  const error = turn.error ?? { code: null, message: 'Unknown error' };
  return (
    <div className={styles.errorRow}>
      <CircleAlert className={styles.errorIcon} aria-hidden="true" />
      <div className={styles.errorBody}>
        <div className={styles.errorTitle}>
          {errorTitle(error)}
          {error.code && (
            <Chip size="sm" tone="danger" mono>
              {error.code}
            </Chip>
          )}
        </div>
        <p className={styles.errorText}>{error.message}</p>
      </div>
      {onRetry && turn.kind === 'typed' && (
        <Button
          size="sm"
          variant="ghost"
          icon={<RotateCcw />}
          onClick={(e) => {
            e.stopPropagation();
            onRetry(turn);
          }}
        >
          Retry
        </Button>
      )}
    </div>
  );
}
