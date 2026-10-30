import type { ReactNode } from 'react';

import { cx } from '@/lib/cx';
import { formatSigned } from '@/lib/format';

import styles from './StatTile.module.css';

export interface StatDelta {
  /** Signed change; the sign picks the arrow and, with `upIsGood`, the color. */
  value: number;
  /** Formats the absolute value (default `formatNumber`); e.g. `(v) => formatMs(v)`. */
  format?: (abs: number) => string;
  /** Whether an increase is good (default true; false for latency, WER, errors). */
  upIsGood?: boolean;
  /** "vs last run", "vs baseline". */
  label?: string;
}

export interface StatTileProps {
  /** Sentence case, no trailing colon. */
  label: ReactNode;
  /** The headline figure, in the serif display. Pass a preformatted string (`formatMs`,
   * `formatPercent`, `formatCompact`). */
  value: ReactNode;
  /** A short unit or qualifier after the value (`ms`, `%`, `/ 1,480 ms`). */
  unit?: ReactNode;
  delta?: StatDelta;
  /** Muted footnote (sample size, date). */
  hint?: ReactNode;
  /** The accent for the one headline number per view. */
  tone?: 'default' | 'accent' | 'ok' | 'warn' | 'danger';
  /** `lg` for a hero figure (56px), `md` (default) 36px, `sm` 28px for dense rows. */
  size?: 'sm' | 'md' | 'lg';
  /** A small sparkline or icon in the top-right corner. */
  aside?: ReactNode;
  className?: string;
}

/** A stat: label, big serif number, optional signed delta and hint. */
export function StatTile({ label, value, unit, delta, hint, tone = 'default', size = 'md', aside, className }: StatTileProps) {
  const valueClass = size === 'lg' ? 'display display-xl' : size === 'sm' ? 'display display-md' : 'display display-lg';
  let deltaTone: 'ok' | 'danger' | 'neutral' = 'neutral';
  if (delta && delta.value !== 0) {
    const good = delta.value > 0 === (delta.upIsGood ?? true);
    deltaTone = good ? 'ok' : 'danger';
  }
  return (
    <div className={cx(styles.tile, styles[size], className)}>
      <div className={styles.top}>
        <div className={styles.label}>{label}</div>
        {aside && <div className={styles.aside}>{aside}</div>}
      </div>
      <div className={cx(styles.value, styles[`tone-${tone}`], valueClass)}>
        {value}
        {unit !== undefined && <span className={styles.unit}>{unit}</span>}
      </div>
      {(delta || hint) && (
        <div className={styles.foot}>
          {delta && (
            <span className={cx(styles.delta, styles[`delta-${deltaTone}`])}>
              <span aria-hidden="true">{delta.value > 0 ? '↑' : delta.value < 0 ? '↓' : '→'}</span>
              {formatSigned(delta.value, delta.format)}
              {delta.label && <span className={styles.deltaLabel}> {delta.label}</span>}
            </span>
          )}
          {hint && <span className={styles.hint}>{hint}</span>}
        </div>
      )}
    </div>
  );
}
