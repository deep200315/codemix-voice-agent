import { Check, ChevronDown } from 'lucide-react';
import { type KeyboardEvent, useState } from 'react';

import { Button } from '@/components/Button/Button';
import { Popover } from '@/components/Popover/Popover';
import { Skeleton } from '@/components/Skeleton/Skeleton';
import type { ConfigInfo } from '@/lib/api';
import { cx } from '@/lib/cx';

import styles from './SystemPicker.module.css';
import { stageEntries, stageLabel, stageSummary } from './systems';

export interface SystemPickerProps {
  /** `GET /v1/configs`; `null` until the first answer. */
  configs: readonly ConfigInfo[] | null;
  /** The selected system's name. */
  value: string | null;
  /** The server's default, tagged in the list. */
  defaultName?: string;
  loading?: boolean;
  error?: unknown;
  onChange: (name: string) => void;
  onRetry?: () => void;
}

/** The header's system select: a button showing the loaded dot and the name, opening a popover
 * with every system's name, description, stage summary and a `cold` tag when its pipeline is
 * not resident yet. A native select cannot show descriptions, hence the popover. */
export function SystemPicker({ configs, value, defaultName, loading = false, error = null, onChange, onRetry }: SystemPickerProps) {
  const [open, setOpen] = useState(false);
  const selected = configs?.find((c) => c.name === value) ?? null;
  const label = selected?.name ?? (configs ? 'Choose a system' : loading ? 'Loading systems…' : 'Systems unavailable');

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const options = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="option"]'));
    if (options.length === 0) return;
    const i = options.findIndex((el) => el === document.activeElement);
    const next = options[(i + (e.key === 'ArrowDown' ? 1 : -1) + options.length) % options.length];
    next?.focus();
    e.preventDefault();
  };

  return (
    <Popover
      open={open}
      onOpenChange={setOpen}
      placement="bottom-end"
      width={380}
      aria-label="Choose a system"
      trigger={
        <Button
          variant="secondary"
          className={styles.trigger}
          icon={<span className={cx(styles.dot, selected?.loaded && styles.loaded)} />}
          iconRight={<ChevronDown />}
          aria-label={`System: ${label}`}
          title={selected?.description || undefined}
        >
          <span className={styles.triggerName}>{label}</span>
        </Button>
      }
    >
      <div className={styles.menu} role="listbox" aria-label="Systems" onKeyDown={onKeyDown}>
        {configs === null && loading && (
          <div className={styles.placeholder}>
            <Skeleton lines={3} />
          </div>
        )}
        {configs === null && !loading && error !== null && (
          <div className={styles.placeholder}>
            <p className={styles.error}>Could not load the systems.</p>
            {onRetry && (
              <button type="button" className={styles.retry} onClick={onRetry}>
                Retry
              </button>
            )}
          </div>
        )}
        {configs?.map((c) => {
          const active = c.name === value;
          return (
            <button
              key={c.name}
              type="button"
              role="option"
              aria-selected={active}
              className={cx(styles.option, active && styles.optionActive)}
              onClick={() => {
                onChange(c.name);
                setOpen(false);
              }}
            >
              <span className={cx(styles.dot, c.loaded && styles.loaded)} aria-hidden="true" />
              <span className={styles.optionBody}>
                <span className={styles.optionName}>
                  {c.name}
                  {c.name === defaultName && <span className={styles.tag}>default</span>}
                  {!c.loaded && (
                    <span className={styles.tag} title="The pipeline loads on its first turn">
                      cold
                    </span>
                  )}
                </span>
                {c.description && <span className={styles.optionDesc}>{c.description}</span>}
                <span className={cx(styles.optionStages, 'mono')} title={stageEntries(c.stages).map(([s, v]) => `${stageLabel(s)} ${v}`).join('\n')}>
                  {stageSummary(c.stages) || c.scenario}
                </span>
              </span>
              {active && <Check className={styles.check} aria-hidden="true" />}
            </button>
          );
        })}
      </div>
    </Popover>
  );
}
