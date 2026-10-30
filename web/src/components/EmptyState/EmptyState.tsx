import type { ReactNode } from 'react';

import { cx } from '@/lib/cx';

import styles from './EmptyState.module.css';

export interface EmptyStateProps {
  /** Serif headline ("Start a call", "No calls yet"). */
  title: ReactNode;
  /** One or two sentences, muted. */
  body?: ReactNode;
  /** Buttons or links. */
  actions?: ReactNode;
  /** A lucide icon (rendered at 28px) or any illustration. */
  icon?: ReactNode;
  /** Extra content under the actions: cards, hints. */
  children?: ReactNode;
  /** `lg` for a whole page, `md` (default) for a card, `sm` for a table body. */
  size?: 'sm' | 'md' | 'lg';
  /** Error tone for failed loads. */
  tone?: 'neutral' | 'danger';
  className?: string;
}

/** The empty, zero-results and error state of a region. */
export function EmptyState({ title, body, actions, icon, children, size = 'md', tone = 'neutral', className }: EmptyStateProps) {
  const titleClass = size === 'lg' ? 'display display-lg' : size === 'md' ? 'display display-md' : 'display display-sm';
  return (
    <div className={cx(styles.root, styles[size], tone === 'danger' && styles.danger, className)} role={tone === 'danger' ? 'alert' : undefined}>
      {icon && <div className={styles.icon}>{icon}</div>}
      <h2 className={cx(styles.title, titleClass)}>{title}</h2>
      {body && <p className={styles.body}>{body}</p>}
      {actions && <div className={styles.actions}>{actions}</div>}
      {children && <div className={styles.extra}>{children}</div>}
    </div>
  );
}
