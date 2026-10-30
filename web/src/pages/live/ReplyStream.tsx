import { Play } from 'lucide-react';

import { cx } from '@/lib/cx';
import { formatClock } from '@/lib/format';

import styles from './ReplyStream.module.css';
import type { ReplyPlayback } from './useReplyPlayback';

export interface ReplyStreamProps {
  /** The streaming playback for this turn, or `null` when the browser cannot play as frames
   * arrive (the bars then only show that audio is coming in). */
  playback: ReplyPlayback | null;
  /** Frames are still arriving (the turn is `speaking`). */
  receiving: boolean;
  className?: string;
}

/** Heights of the animated bars, a fixed pattern so the strip is lively but not random. */
const BAR_HEIGHTS = [0.45, 0.7, 1, 0.6, 0.85, 0.5, 0.95, 0.65, 0.8, 0.5, 1, 0.7, 0.55, 0.9, 0.6, 0.75, 0.45, 0.85, 0.65, 1, 0.5, 0.8, 0.6, 0.7];

/** The reply row while the voice streams in: animated bars (the agent is speaking), played /
 * received time, a "live" mark while frames are still arriving, and "Tap to play" when the
 * browser's autoplay policy held the audio back. Takes the row the scrubbable player gets once
 * the clip is whole, at the same height, so the card does not jump. */
export function ReplyStream({ playback, receiving, className }: ReplyStreamProps) {
  const blocked = playback?.state === 'blocked';
  const playing = playback?.state === 'playing';
  const played = playback?.playedSeconds ?? 0;
  const queued = playback?.queuedSeconds ?? 0;
  return (
    <div className={cx(styles.stream, blocked && styles.blocked, className)} role="group" aria-label="Reply audio, streaming">
      {blocked && playback ? (
        <button type="button" className={styles.tap} onClick={playback.resume} title="The browser needs a tap before it plays audio">
          <Play aria-hidden="true" />
          Tap to play
        </button>
      ) : (
        <span className={styles.bars} role="img" aria-label={playing ? 'Playing the reply as it arrives' : 'Reply audio arriving'}>
          {BAR_HEIGHTS.map((h, i) => (
            <i key={i} style={{ height: `${Math.round(h * 100)}%`, animationDelay: `${((i % 7) * 0.13).toFixed(2)}s` }} />
          ))}
        </span>
      )}
      <span className={cx(styles.time, 'mono')} title={blocked ? 'Received so far' : 'Played / received so far'}>
        {playback ? (blocked ? formatClock(queued) : `${formatClock(played)} / ${formatClock(queued)}`) : 'streaming'}
      </span>
      {receiving && (
        <span className={styles.live}>
          <span className={styles.liveDot} aria-hidden="true" />
          live
        </span>
      )}
    </div>
  );
}
