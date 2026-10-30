import { forwardRef, type HTMLAttributes, type ReactNode, type Ref } from 'react';

import { cx } from '@/lib/cx';

import styles from './Card.module.css';

export interface CardProps extends Omit<HTMLAttributes<HTMLElement>, 'title'> {
  /** Header title (serif when `serifTitle`, otherwise 14px medium). */
  title?: ReactNode;
  /** Muted one-liner under the title. */
  subtitle?: ReactNode;
  /** Right side of the header: buttons, chips, a select. */
  actions?: ReactNode;
  /** Eval sections use the serif display for their titles. */
  serifTitle?: boolean;
  /** Body padding: `md` 20px (default), `sm` 12px, `none` for tables that bleed to the edge. */
  padding?: 'none' | 'sm' | 'md';
  /** Optional footer row (pagination, hints). */
  footer?: ReactNode;
  /** Render as another element (`section`, `article`). */
  as?: 'div' | 'section' | 'article' | 'aside';
  children?: ReactNode;
}

/** The surface everything sits on: radius 14px, 1px border, no shadow. */
export const Card = forwardRef<HTMLElement, CardProps>(function Card(
  { title, subtitle, actions, serifTitle = false, padding = 'md', footer, as = 'div', className, children, ...rest },
  ref,
) {
  const Tag = as;
  const hasHeader = title !== undefined || subtitle !== undefined || actions !== undefined;
  return (
    <Tag ref={ref as Ref<HTMLDivElement>} className={cx(styles.card, className)} {...rest}>
      {hasHeader && (
        <header className={styles.header}>
          <div className={styles.heading}>
            {title !== undefined && (
              <h2 className={cx(styles.title, serifTitle && 'display display-sm')}>{title}</h2>
            )}
            {subtitle !== undefined && <p className={styles.subtitle}>{subtitle}</p>}
          </div>
          {actions !== undefined && <div className={styles.actions}>{actions}</div>}
        </header>
      )}
      <div className={cx(styles.body, styles[`pad-${padding}`])}>{children}</div>
      {footer !== undefined && <footer className={styles.footer}>{footer}</footer>}
    </Tag>
  );
});
