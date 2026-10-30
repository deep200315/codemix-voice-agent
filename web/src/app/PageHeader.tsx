import { ArrowLeft } from 'lucide-react';
import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';

import { cx } from '@/lib/cx';

import styles from './PageHeader.module.css';

export interface PageHeaderProps {
  /** Serif page title. */
  title: ReactNode;
  /** One muted line under the title. */
  subtitle?: ReactNode;
  /** Right-aligned controls: selects, chips, buttons. Wraps under 720px. */
  actions?: ReactNode;
  /** A back link above the title (`{ to: '/calls', label: 'Calls' }`). */
  backTo?: { to: string; label: string };
  /** Chips or meta next to the title (call id, language). */
  meta?: ReactNode;
  className?: string;
}

/** The header row every page starts with. */
export function PageHeader({ title, subtitle, actions, backTo, meta, className }: PageHeaderProps) {
  return (
    <header className={cx(styles.header, className)}>
      <div className={styles.text}>
        {backTo && (
          <Link to={backTo.to} className={styles.back}>
            <ArrowLeft size={14} aria-hidden="true" />
            {backTo.label}
          </Link>
        )}
        <div className={styles.titleRow}>
          <h1 className={cx(styles.title, 'display display-lg')}>{title}</h1>
          {meta && <div className={styles.meta}>{meta}</div>}
        </div>
        {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
      </div>
      {actions && <div className={styles.actions}>{actions}</div>}
    </header>
  );
}
