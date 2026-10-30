import { AudioLines, PhoneForwarded, ShieldAlert } from 'lucide-react';
import type { ReactNode } from 'react';

import { Chip } from '@/components';

import { FLAG_LABELS, FLAG_ORDER, FLAG_TONES, type FlagName, flagCounts } from './callModel';
import styles from './FlagChips.module.css';

const FLAG_ICONS: Record<FlagName, ReactNode> = {
  low_confidence: <AudioLines />,
  guard_triggered: <ShieldAlert />,
  handoff: <PhoneForwarded />,
};

export interface FlagChipsProps {
  /** A summary's counts or one turn's booleans. */
  flags: Record<FlagName, number | boolean>;
  size?: 'sm' | 'md';
  /** Shown when no flag is raised (default: a faint dash). */
  empty?: ReactNode;
}

/** The low confidence / guard / handoff chips, with a count when a flag fired more than once. */
export function FlagChips({ flags, size = 'sm', empty }: FlagChipsProps) {
  const counts = flagCounts(flags);
  const raised = FLAG_ORDER.filter((name) => counts[name] > 0);
  if (raised.length === 0) {
    return (
      <span className={styles.empty} aria-label="No flags">
        {empty ?? '—'}
      </span>
    );
  }
  return (
    <span className={styles.list} role="list" aria-label="Flags">
      {raised.map((name) => (
        <Chip key={name} role="listitem" size={size} tone={FLAG_TONES[name]} icon={FLAG_ICONS[name]} title={`${FLAG_LABELS[name]}: ${counts[name]} ${counts[name] === 1 ? 'turn' : 'turns'}`}>
          {FLAG_LABELS[name]}
          {counts[name] > 1 && <span className={styles.count}>×{counts[name]}</span>}
        </Chip>
      ))}
    </span>
  );
}
