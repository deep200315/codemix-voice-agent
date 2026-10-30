import styles from './Chart.module.css';
import type { LinearScale } from './scale';

export interface XAxisProps {
  scale: LinearScale;
  ticks: readonly number[];
  /** Vertical extent of the gridlines. */
  top: number;
  bottom: number;
  format: (value: number) => string;
}

/** Value axis of a horizontal bar chart: solid hairline gridlines (the baseline one step
 * stronger) and mono tick labels under the plot. */
export function XAxis({ scale, ticks, top, bottom, format }: XAxisProps) {
  const last = ticks.length - 1;
  return (
    <g aria-hidden="true">
      {ticks.map((t, i) => {
        const x = Math.round(scale.map(t)) + 0.5;
        return (
          <g key={t}>
            <line x1={x} x2={x} y1={top} y2={bottom} className={t === 0 ? styles.baseline : styles.grid} />
            <text x={x} y={bottom + 16} textAnchor={i === 0 ? 'start' : i === last ? 'end' : 'middle'} className={styles.tick}>
              {format(t)}
            </text>
          </g>
        );
      })}
    </g>
  );
}

export interface ReferenceLine {
  value: number;
  /** Shown above the plot ("budget", "always-large"). */
  label?: string;
}

export interface ReferenceLinesProps {
  scale: LinearScale;
  references: readonly ReferenceLine[];
  top: number;
  bottom: number;
  /** Right edge of the plot, to flip labels that would overflow. */
  right: number;
}

/** Vertical reference lines (a budget, a target, 100%) with their labels along the top. */
export function ReferenceLines({ scale, references, top, bottom, right }: ReferenceLinesProps) {
  return (
    <g aria-hidden="true">
      {references.map((ref, i) => {
        const x = Math.round(scale.map(ref.value)) + 0.5;
        const flip = x > right - 80;
        return (
          <g key={`${ref.value}-${i}`}>
            <line x1={x} x2={x} y1={top - 4} y2={bottom} className={styles.reference} />
            {ref.label && (
              <text x={flip ? x - 5 : x + 5} y={top - 9} textAnchor={flip ? 'end' : 'start'} className={styles.referenceLabel}>
                {ref.label}
              </text>
            )}
          </g>
        );
      })}
    </g>
  );
}
