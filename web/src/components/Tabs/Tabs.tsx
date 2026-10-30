import { type KeyboardEvent, type ReactNode, useId, useRef } from 'react';

import { cx } from '@/lib/cx';

import { panelId, tabId } from './tabIds';
import styles from './Tabs.module.css';

export interface TabItem<K extends string = string> {
  id: K;
  label: ReactNode;
  /** A count badge after the label. */
  count?: number;
  icon?: ReactNode;
  disabled?: boolean;
}

export interface TabsProps<K extends string = string> {
  tabs: readonly TabItem<K>[];
  value: K;
  onChange: (id: K) => void;
  /** Required for screen readers unless `aria-labelledby` is given. */
  'aria-label'?: string;
  'aria-labelledby'?: string;
  /** `line` (default) underlines the active tab; `pill` is a segmented control. */
  variant?: 'line' | 'pill';
  size?: 'sm' | 'md';
  /** Stretch tabs to fill the row. */
  stretch?: boolean;
  className?: string;
  /** Prefix for the `id`s that `TabPanel` links to; defaults to a generated one. */
  idPrefix?: string;
}

/** A WAI-ARIA tab list with arrow-key navigation. Pair with `TabPanel`, or render the panel
 * yourself with `role="tabpanel"` and `aria-labelledby={tabId(prefix, id)}`. */
export function Tabs<K extends string = string>({
  tabs,
  value,
  onChange,
  variant = 'line',
  size = 'md',
  stretch = false,
  className,
  idPrefix,
  ...aria
}: TabsProps<K>) {
  const autoId = useId();
  const prefix = idPrefix ?? autoId;
  const listRef = useRef<HTMLDivElement>(null);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const enabled = tabs.filter((t) => !t.disabled);
    const index = enabled.findIndex((t) => t.id === value);
    if (index < 0) return;
    let next: TabItem<K> | undefined;
    if (e.key === 'ArrowRight') next = enabled[(index + 1) % enabled.length];
    else if (e.key === 'ArrowLeft') next = enabled[(index - 1 + enabled.length) % enabled.length];
    else if (e.key === 'Home') next = enabled[0];
    else if (e.key === 'End') next = enabled[enabled.length - 1];
    if (!next) return;
    e.preventDefault();
    onChange(next.id);
    listRef.current?.querySelector<HTMLButtonElement>(`#${CSS.escape(tabId(prefix, next.id))}`)?.focus();
  };

  return (
    <div
      ref={listRef}
      role="tablist"
      aria-label={aria['aria-label']}
      aria-labelledby={aria['aria-labelledby']}
      className={cx(styles.list, styles[variant], styles[size], stretch && styles.stretch, className)}
      onKeyDown={onKeyDown}
    >
      {tabs.map((t) => {
        const active = t.id === value;
        return (
          <button
            key={t.id}
            type="button"
            role="tab"
            id={tabId(prefix, t.id)}
            aria-selected={active}
            aria-controls={panelId(prefix, t.id)}
            tabIndex={active ? 0 : -1}
            disabled={t.disabled}
            className={cx(styles.tab, active && styles.active)}
            onClick={() => onChange(t.id)}
          >
            {t.icon && <span className={styles.icon}>{t.icon}</span>}
            <span>{t.label}</span>
            {t.count !== undefined && <span className={styles.count}>{t.count}</span>}
          </button>
        );
      })}
    </div>
  );
}

export interface TabPanelProps {
  /** The same `idPrefix` passed to `Tabs`. */
  idPrefix: string;
  id: string;
  active: boolean;
  children: ReactNode;
  className?: string;
  /** Keep inactive panels mounted (hidden) instead of unmounting them. */
  keepMounted?: boolean;
}

/** The content of one tab. */
export function TabPanel({ idPrefix, id, active, children, className, keepMounted = false }: TabPanelProps) {
  if (!active && !keepMounted) return null;
  return (
    <div role="tabpanel" id={panelId(idPrefix, id)} aria-labelledby={tabId(idPrefix, id)} hidden={!active} tabIndex={0} className={cx(styles.panel, className)}>
      {children}
    </div>
  );
}
