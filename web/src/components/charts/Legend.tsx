import { cx } from '@/lib/cx';

import styles from './Chart.module.css';

export interface LegendItem {
  key: string;
  label: string;
  color: string;
  /** Shown after the label in mono (totals of a single stacked bar). */
  value?: string;
}

/** The identity channel of a multi-series chart: a swatch and the series name. A single series
 * needs none (the title says what is plotted), so callers pass it only for two or more. */
export function Legend({ items, className }: { items: readonly LegendItem[]; className?: string }) {
  return (
    <ul className={cx(styles.legend, className)} aria-label="Legend">
      {items.map((item) => (
        <li key={item.key} className={styles.legendItem}>
          <span className={styles.swatch} style={{ background: item.color }} aria-hidden="true" />
          <span className="truncate">{item.label}</span>
          {item.value !== undefined && <span className={styles.legendValue}>{item.value}</span>}
        </li>
      ))}
    </ul>
  );
}
