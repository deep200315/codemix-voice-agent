import type { CSSProperties } from 'react';

import { cx } from '@/lib/cx';

import styles from './Skeleton.module.css';

export interface SkeletonProps {
  /** CSS width (default 100%). */
  width?: number | string;
  /** CSS height (default 14px, one text line). */
  height?: number | string;
  /** Border radius (default 6px); `'50%'` for an avatar-like circle. */
  radius?: number | string;
  /** Render this many text lines, the last one shorter. */
  lines?: number;
  className?: string;
  style?: CSSProperties;
}

/** A shimmering placeholder while data loads. Hidden from assistive tech; put a visible
 * "Loading…" or `aria-busy` on the region instead. */
export function Skeleton({ width, height = 14, radius = 6, lines, className, style }: SkeletonProps) {
  if (lines && lines > 1) {
    return (
      <div className={cx(styles.lines, className)} style={style} aria-hidden="true">
        {Array.from({ length: lines }, (_, i) => (
          <span
            key={i}
            className={styles.block}
            style={{ width: i === lines - 1 ? '60%' : width ?? '100%', height, borderRadius: radius }}
          />
        ))}
      </div>
    );
  }
  return <span className={cx(styles.block, className)} style={{ width: width ?? '100%', height, borderRadius: radius, ...style }} aria-hidden="true" />;
}
