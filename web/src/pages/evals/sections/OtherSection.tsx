import { Card } from '@/components/Card/Card';
import { Chip } from '@/components/Chip/Chip';
import type { ResultEntry } from '@/lib/api';
import { formatNumber } from '@/lib/format';

import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { SectionErrorBoundary } from '../Section';

/** Result kinds the page has no section for yet: each file as a key/value table. */
export function OtherSection({ entries }: { entries: readonly ResultEntry[] }) {
  if (entries.length === 0) return null;
  const kinds = [...new Set(entries.map((e) => e.kind))].sort();
  return (
    <Card
      as="section"
      id="other"
      serifTitle
      title="Other results"
      subtitle="Result files of a kind this page does not chart yet, shown field by field."
      className={styles.section}
      actions={
        <>
          {kinds.map((k) => (
            <Chip key={k} size="sm">
              {k}
            </Chip>
          ))}
          <Chip size="sm" mono>
            {formatNumber(entries.length, 0)} {entries.length === 1 ? 'file' : 'files'}
          </Chip>
        </>
      }
    >
      <SectionErrorBoundary name="Other results">
        <div className={styles.body}>
          <UnknownResults entries={entries} reason="No section knows this kind yet." />
        </div>
      </SectionErrorBoundary>
    </Card>
  );
}
