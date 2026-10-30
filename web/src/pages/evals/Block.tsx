import type { ReactNode } from 'react';

import styles from './EvalsPage.module.css';

export interface BlockProps {
  /** 13px medium heading of a chart or table inside a section. */
  title: ReactNode;
  /** Faint note on the right (sample size, how to read it). */
  hint?: ReactNode;
  children: ReactNode;
}

/** A titled block inside a section card: a chart or a table with its one-line explanation. */
export function Block({ title, hint, children }: BlockProps) {
  return (
    <div className={styles.block}>
      <div className={styles.blockHead}>
        <h3 className={styles.blockTitle}>{title}</h3>
        {hint !== undefined && <span className={styles.blockHint}>{hint}</span>}
      </div>
      {children}
    </div>
  );
}

/** Hairline frame around a `Table` so it sits inside a padded card. */
export function TableFrame({ children }: { children: ReactNode }) {
  return <div className={styles.tableFrame}>{children}</div>;
}

export interface NameCellProps {
  name: string;
  /** Second, faint line (the model, a path). */
  sub?: string | null;
}

/** A mono system or run name with an optional faint second line. */
export function NameCell({ name, sub }: NameCellProps) {
  return (
    <div className={styles.cellStack}>
      <span className="mono">{name}</span>
      {sub && (
        <span className={styles.cellSub} title={sub}>
          {sub}
        </span>
      )}
    </div>
  );
}
