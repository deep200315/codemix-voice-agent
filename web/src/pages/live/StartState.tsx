import { Check, Keyboard, Mic, MicOff, RefreshCw } from 'lucide-react';

import { Button } from '@/components/Button/Button';
import { EmptyState } from '@/components/EmptyState/EmptyState';
import { Kbd } from '@/components/Kbd/Kbd';
import { Skeleton } from '@/components/Skeleton/Skeleton';
import type { ConfigInfo } from '@/lib/api';
import { cx } from '@/lib/cx';

import styles from './StartState.module.css';
import { stageEntries, stageLabel } from './systems';

export interface StartStateProps {
  configs: readonly ConfigInfo[] | null;
  defaultName?: string;
  /** The selected system's name; its card gets the selected look. */
  selected: string | null;
  loading: boolean;
  error: unknown;
  onSelect: (name: string) => void;
  onRetry: () => void;
  /** Whether this browser can record at all; changes the hint. */
  micSupported: boolean;
}

function describe(error: unknown): string {
  if (error instanceof Error) return 'detail' in error && typeof error.detail === 'string' ? error.detail : error.message;
  return 'The server did not answer.';
}

/** The thread before the first turn: a serif headline, the systems as cards (pick one by
 * clicking it) and the mic / typing hint. */
export function StartState({ configs, defaultName, selected, loading, error, onSelect, onRetry, micSupported }: StartStateProps) {
  return (
    <EmptyState
      size="lg"
      title="Start a call"
      body="Pick a system, then talk or type. Every turn shows the transcript, the agent's reply and a trace of each stage."
      className={styles.root}
    >
      {configs === null && !loading && error !== null ? (
        <EmptyState
          size="sm"
          tone="danger"
          title="Could not load the systems"
          body={describe(error)}
          actions={
            <Button icon={<RefreshCw />} onClick={onRetry}>
              Retry
            </Button>
          }
        />
      ) : (
        <ul className={styles.cards} aria-label="Systems" aria-busy={configs === null || undefined}>
          {configs
            ? configs.map((c) => (
                <li key={c.name}>
                  <SystemCard config={c} isDefault={c.name === defaultName} selected={c.name === selected} onSelect={onSelect} />
                </li>
              ))
            : [0, 1, 2].map((i) => (
                <li key={i} className={styles.skeletonCard}>
                  <Skeleton width="55%" height={16} />
                  <Skeleton lines={3} />
                </li>
              ))}
        </ul>
      )}
      <p className={styles.hint}>
        {micSupported ? (
          <>
            <Mic className={styles.hintIcon} aria-hidden="true" />
            Click the mic or hold <Kbd>Space</Kbd> to talk
          </>
        ) : (
          <>
            <MicOff className={styles.hintIcon} aria-hidden="true" />
            Typed turns only here: the mic needs https or localhost
          </>
        )}
        <span className={styles.hintSep} aria-hidden="true">
          ·
        </span>
        <Keyboard className={styles.hintIcon} aria-hidden="true" />
        Type and press <Kbd>Enter</Kbd>
      </p>
    </EmptyState>
  );
}

function SystemCard({ config, isDefault, selected, onSelect }: { config: ConfigInfo; isDefault: boolean; selected: boolean; onSelect: (name: string) => void }) {
  const stages = stageEntries(config.stages).slice(0, 4);
  return (
    <button type="button" className={cx(styles.card, selected && styles.cardSelected)} onClick={() => onSelect(config.name)} aria-pressed={selected}>
      <span className={styles.cardHead}>
        <span className={cx(styles.dot, config.loaded && styles.loaded)} aria-hidden="true" />
        <span className={styles.cardName}>{config.name}</span>
        {isDefault && <span className={styles.tag}>default</span>}
        {selected && <Check className={styles.cardCheck} aria-hidden="true" />}
      </span>
      <span className={styles.cardDesc}>{config.description || 'No description.'}</span>
      {stages.length > 0 && (
        <span className={styles.stages}>
          {stages.map(([stage, version]) => (
            <span key={stage} className={styles.stage}>
              <span className={styles.stageKey}>{stageLabel(stage)}</span>
              <span className={cx(styles.stageValue, 'mono')} title={version}>
                {version}
              </span>
            </span>
          ))}
        </span>
      )}
      <span className={styles.cardFoot}>
        {config.loaded ? 'Loaded' : 'Loads on the first turn'} · {config.scenario}
      </span>
    </button>
  );
}
