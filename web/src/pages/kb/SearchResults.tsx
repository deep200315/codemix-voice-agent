import { SearchX } from 'lucide-react';

import { Button } from '@/components/Button/Button';
import { Card } from '@/components/Card/Card';
import { EmptyState } from '@/components/EmptyState/EmptyState';
import { Skeleton } from '@/components/Skeleton/Skeleton';
import type { Chunk } from '@/lib/api';
import { cx } from '@/lib/cx';
import { formatFixed } from '@/lib/format';

import { ChunkIdChip } from './ChunkIdChip';
import { ChunkText } from './ChunkText';
import { Crumbs } from './Crumbs';
import { bestScore, docIdOf, errorMessage, humanizeDocId, type KbDocument, relativeScore, splitChunkText } from './kbModel';
import styles from './SearchResults.module.css';

const MAX_SKELETON_ROWS = 6;

export interface SearchResultsProps {
  /** The query the results answer. */
  query: string;
  /** The retriever's top-k, best first; `null` until the first answer. */
  results: readonly Chunk[] | null;
  /** The listing's documents, to name a result's source. */
  documents: readonly KbDocument[];
  /** Words to mark in the result text. */
  terms: readonly string[];
  /** A request is in flight (results, when present, are the previous answer). */
  loading: boolean;
  /** The request has been running for a while: the first search on a system builds its retriever. */
  slow: boolean;
  error: unknown;
  /** Rows to draw while nothing has answered yet. */
  k: number;
  onRetry: () => void;
}

/** The retriever's ranked results: rank, score bar against the best score, the chunk id and its
 * text with the query words marked. */
export function SearchResults({ query, results, documents, terms, loading, slow, error, k, onRetry }: SearchResultsProps) {
  if (error) {
    return (
      <Card padding="none">
        <EmptyState
          tone="danger"
          icon={<SearchX />}
          title="Search is unavailable"
          body={errorMessage(error)}
          actions={
            <Button variant="primary" onClick={onRetry}>
              Retry
            </Button>
          }
        />
      </Card>
    );
  }

  // nothing answered yet, or the previous answer was empty: "No matches" must not show while loading
  if (results === null || (loading && results.length === 0)) {
    return (
      <Card padding="none" aria-busy="true" aria-label="Searching">
        {slow && <p className={styles.slow}>Still working: the first search on a system builds its retriever, which can take a moment.</p>}
        <ul className={styles.list} aria-hidden="true">
          {Array.from({ length: Math.min(k, MAX_SKELETON_ROWS) }, (_, i) => (
            <li key={i} className={styles.result}>
              <Skeleton width={18} height={22} />
              <div className={styles.score}>
                <Skeleton height={6} radius={999} />
                <Skeleton width={44} height={12} />
              </div>
              <div className={styles.content}>
                <Skeleton width={i % 2 ? 150 : 180} height={20} radius={999} />
                <Skeleton lines={3} />
              </div>
            </li>
          ))}
        </ul>
      </Card>
    );
  }

  if (results.length === 0) {
    return (
      <Card padding="none">
        <EmptyState icon={<SearchX />} title="No matches" body={`The retriever returned nothing for “${query}”. Try other words, or a larger top-k.`} />
      </Card>
    );
  }

  const best = bestScore(results);
  return (
    <Card padding="none" aria-busy={loading || undefined} className={cx(loading && styles.stale)}>
      <ol className={styles.list} aria-label="Search results">
        {results.map((chunk, i) => {
          const { crumbs, body } = splitChunkText(chunk.text);
          const title = documents.find((d) => d.source === chunk.source)?.title ?? humanizeDocId(docIdOf(chunk.id));
          const ratio = relativeScore(chunk.score, best);
          return (
            <li key={chunk.id} className={cx(styles.result, i === 0 && styles.top)}>
              <span className={cx(styles.rank, 'display display-sm')}>
                <span className="sr-only">Rank </span>
                {i + 1}
              </span>
              <div className={styles.score}>
                <div
                  className={styles.track}
                  role="meter"
                  aria-label="Score"
                  aria-valuemin={0}
                  aria-valuemax={best ?? 1}
                  aria-valuenow={chunk.score === null ? undefined : Math.max(0, chunk.score)}
                  aria-valuetext={chunk.score === null ? 'unscored' : formatFixed(chunk.score, 3)}
                >
                  <div className={styles.fill} style={{ width: `${Math.round(ratio * 100)}%` }} />
                </div>
                <span className={cx(styles.scoreValue, 'mono')} aria-hidden="true">
                  {chunk.score === null ? '—' : formatFixed(chunk.score, 3)}
                </span>
              </div>
              <div className={styles.content}>
                <div className={styles.meta}>
                  <ChunkIdChip id={chunk.id} />
                  <Crumbs crumbs={crumbs.length > 0 ? crumbs : [title]} />
                </div>
                <ChunkText text={body} terms={terms} clamp />
              </div>
            </li>
          );
        })}
      </ol>
    </Card>
  );
}
