import { ChevronRight } from 'lucide-react';
import { Fragment } from 'react';

import { cx } from '@/lib/cx';

import styles from './Crumbs.module.css';

export interface CrumbsProps {
  /** The heading path, outermost first. */
  crumbs: readonly string[];
  className?: string;
}

/** A chunk's heading path as muted breadcrumbs: `Late fees › Grace period`. */
export function Crumbs({ crumbs, className }: CrumbsProps) {
  if (crumbs.length === 0) return null;
  return (
    <span className={cx(styles.crumbs, className)}>
      {crumbs.map((crumb, i) => (
        <Fragment key={`${i}-${crumb}`}>
          {i > 0 && <ChevronRight className={styles.sep} aria-hidden="true" />}
          <span className={styles.crumb}>{crumb}</span>
        </Fragment>
      ))}
    </span>
  );
}
