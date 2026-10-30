import { Pause, Play } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { computeWaveform, decodeToFloat } from '@/lib/audio';
import { cx } from '@/lib/cx';
import { formatClock } from '@/lib/format';

import styles from './AudioPlayer.module.css';

export type AudioSource = Blob | string;

export interface AudioPlayerProps {
  /** A WAV `Blob` (from `encodeWav` or `fetchCallAudio`) or a URL (`callAudioUrl`). */
  src: AudioSource | null | undefined;
  /** Start playing as soon as the clip is ready (agent replies on the live page). */
  autoPlay?: boolean;
  /** Dense variant for caller clips in the thread. */
  compact?: boolean;
  /** Number of waveform bars (default 64, 40 compact). */
  bars?: number;
  /** Accessible name of the play button, e.g. "Play agent reply". */
  label?: string;
  /** Known duration in seconds, shown before metadata loads. */
  durationHint?: number;
  onPlay?: () => void;
  onPause?: () => void;
  onEnded?: () => void;
  className?: string;
}

type Status = 'idle' | 'loading' | 'ready' | 'error';

interface Waveform {
  src: AudioSource;
  bars: number[];
  /** Seconds, from the decoded samples. */
  duration: number;
}

/** Play / pause, a scrubbable waveform and the duration, for one clip. The waveform is the RMS
 * of the decoded audio per bar; when decoding fails (or there is no `AudioContext`) a flat
 * strip takes its place so the player still works. */
export function AudioPlayer({ src, autoPlay = false, compact = false, bars, label = 'Play', durationHint, onPlay, onPause, onEnded, className }: AudioPlayerProps) {
  const barCount = bars ?? (compact ? 40 : 64);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [status, setStatus] = useState<Status>('idle');
  const [playing, setPlaying] = useState(false);
  const [mediaDuration, setMediaDuration] = useState(0);
  const [current, setCurrent] = useState(0);
  const [waveform, setWaveform] = useState<Waveform | null>(null);
  const flat = useMemo(() => new Array<number>(barCount).fill(0.18), [barCount]);

  // The element's source is set imperatively so a Blob's object URL can be revoked when it
  // changes; the `autoplay` attribute applies to each new resource.
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    if (!src) {
      audio.removeAttribute('src');
      audio.load();
      return;
    }
    const objectUrl = typeof src === 'string' ? null : URL.createObjectURL(src);
    audio.src = objectUrl ?? (src as string);
    return () => {
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [src]);

  // Waveform from the decoded samples, remembered with the source it belongs to.
  useEffect(() => {
    if (!src) return;
    let cancelled = false;
    const run = async () => {
      try {
        const source = typeof src === 'string' ? await (await fetch(src)).blob() : src;
        const { samples, sampleRate } = await decodeToFloat(source);
        if (!cancelled) setWaveform({ src, bars: computeWaveform(samples, barCount), duration: samples.length / sampleRate });
      } catch {
        // keep the flat strip
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [src, barCount]);

  const toggle = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) void audio.play().catch(() => setStatus('error'));
    else audio.pause();
  }, []);

  const seek = useCallback((seconds: number) => {
    const audio = audioRef.current;
    if (!audio || !Number.isFinite(seconds)) return;
    audio.currentTime = Math.max(0, Math.min(seconds, audio.duration || seconds));
    setCurrent(audio.currentTime);
  }, []);

  const levels = src && waveform && waveform.src === src ? waveform.bars : null;
  const total = mediaDuration > 0 ? mediaDuration : (levels && waveform ? waveform.duration : 0) || durationHint || 0;
  const progress = total ? Math.min(1, current / total) : 0;
  const shown = levels ?? flat;
  const unavailable = !src || status === 'error';

  return (
    <div className={cx(styles.player, compact && styles.compact, status === 'error' && styles.error, className)}>
      <audio
        ref={audioRef}
        preload="auto"
        autoPlay={autoPlay}
        onEmptied={() => {
          setStatus('idle');
          setPlaying(false);
          setCurrent(0);
          setMediaDuration(0);
        }}
        onLoadStart={() => {
          setStatus('loading');
          setCurrent(0);
        }}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setMediaDuration(d);
          setStatus('ready');
        }}
        onCanPlay={() => setStatus((s) => (s === 'error' ? s : 'ready'))}
        onDurationChange={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setMediaDuration(d);
        }}
        onTimeUpdate={(e) => setCurrent(e.currentTarget.currentTime)}
        onPlay={() => {
          setPlaying(true);
          onPlay?.();
        }}
        onPause={() => {
          setPlaying(false);
          onPause?.();
        }}
        onEnded={() => {
          setPlaying(false);
          setCurrent(0);
          onEnded?.();
        }}
        onError={() => {
          if (src) setStatus('error');
        }}
      />
      <button type="button" className={styles.toggle} onClick={toggle} disabled={unavailable} aria-label={playing ? 'Pause' : label} aria-pressed={playing}>
        {playing ? <Pause /> : <Play className={styles.playIcon} />}
      </button>
      <div className={styles.track}>
        <div className={styles.bars} aria-hidden="true">
          {shown.map((level, i) => {
            const played = total > 0 && (i + 0.5) / shown.length <= progress;
            return <span key={i} className={cx(styles.bar, played && styles.played)} style={{ height: `${Math.max(8, Math.round(level * 100))}%` }} />;
          })}
        </div>
        <input
          type="range"
          className={styles.scrub}
          min={0}
          max={total || 1}
          step={0.01}
          value={total ? current : 0}
          disabled={!total || unavailable}
          aria-label="Seek"
          aria-valuetext={`${formatClock(current)} of ${formatClock(total)}`}
          onChange={(e) => seek(Number(e.currentTarget.value))}
        />
      </div>
      <span className={cx(styles.time, 'mono')}>
        {status === 'error' ? 'unavailable' : playing || current > 0 ? `${formatClock(current)} / ${formatClock(total)}` : formatClock(total)}
      </span>
    </div>
  );
}
