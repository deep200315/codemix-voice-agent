import { Quote } from 'lucide-react';
import { useState } from 'react';

import { Chip } from '@/components/Chip/Chip';
import { Popover } from '@/components/Popover/Popover';
import { Skeleton } from '@/components/Skeleton/Skeleton';

import styles from './CitationChip.module.css';
import { useChunks } from './useChunks';

export interface CitationChipProps {
  /** A KB chunk id as the reply cites it (`<source>#<n>`). */
  id: string;
  /** System whose knowledge base to look in; the server default when unset. */
  config?: string;
}

/** A citation on an agent message: a mono chip that opens a popover with the chunk's source
 * and text (`GET /v1/kb?ids=`), fetched the first time it opens. */
export function CitationChip({ id, config }: CitationChipProps) {
  const [open, setOpen] = useState(false);
  const { chunks, loading, error, retry } = useChunks([id], config, open);
  const chunk = chunks[id];

  return (
    <Popover
      open={open}
      onOpenChange={setOpen}
      placement="bottom-start"
      width={360}
      aria-label={`Citation ${id}`}
      trigger={
        <Chip size="sm" mono icon={<Quote />} title={`Cited chunk ${id}`} onClick={(e) => e.stopPropagation()}>
          {id}
        </Chip>
      }
    >
      <div className={styles.popover}>
        <div className={styles.head}>
          <span className={`eyebrow ${styles.source}`} title={chunk?.source}>
            {chunk?.source || 'Knowledge base'}
          </span>
          <span className={`mono faint ${styles.id}`}>{id}</span>
        </div>
        {loading && <Skeleton lines={3} />}
        {!loading && error !== null && (
          <p className={styles.error}>
            Could not load this chunk.
            <button type="button" className={styles.retry} onClick={retry}>
              Retry
            </button>
          </p>
        )}
        {!loading && error === null && chunk === null && <p className="muted">This id is not in the knowledge base.</p>}
        {chunk && <p className={styles.text}>{chunk.text}</p>}
      </div>
    </Popover>
  );
}
