import { ChevronRight, FileText } from 'lucide-react';
import { useId } from 'react';

import { Card } from '@/components/Card/Card';
import { Chip } from '@/components/Chip/Chip';
import { cx } from '@/lib/cx';
import { pluralize } from '@/lib/format';

import { ChunkIdChip } from './ChunkIdChip';
import { ChunkText } from './ChunkText';
import { Crumbs } from './Crumbs';
import styles from './DocumentList.module.css';
import { type KbDocument, splitChunkText } from './kbModel';

export interface DocumentListProps {
  documents: readonly KbDocument[];
  /** Sources of the expanded documents. */
  expanded: ReadonlySet<string>;
  onToggle: (source: string) => void;
}

/** The scenario's documents as one list; each row opens into its chunks. */
export function DocumentList({ documents, expanded, onToggle }: DocumentListProps) {
  return (
    <Card padding="none" as="section" aria-label="Documents">
      <ul className={styles.list}>
        {documents.map((doc) => (
          <li key={doc.source}>
            <DocumentRow doc={doc} expanded={expanded.has(doc.source)} onToggle={() => onToggle(doc.source)} />
          </li>
        ))}
      </ul>
    </Card>
  );
}

interface DocumentRowProps {
  doc: KbDocument;
  expanded: boolean;
  onToggle: () => void;
}

function DocumentRow({ doc, expanded, onToggle }: DocumentRowProps) {
  const id = useId();
  const headingId = `${id}-heading`;
  const regionId = `${id}-chunks`;
  return (
    <article className={cx(styles.doc, expanded && styles.expanded)}>
      <h2 className={styles.heading}>
        <button type="button" id={headingId} className={styles.toggle} aria-expanded={expanded} aria-controls={expanded ? regionId : undefined} onClick={onToggle}>
          <ChevronRight className={styles.chevron} aria-hidden="true" />
          <FileText className={styles.fileIcon} aria-hidden="true" />
          <span className={styles.text}>
            <span className={styles.title}>{doc.title}</span>
            <span className={styles.meta}>
              <span className={styles.source}>{doc.source}</span>
              {doc.sections.length > 0 && <span className={styles.sections}>{doc.sections.join(' · ')}</span>}
            </span>
          </span>
          <Chip size="sm" mono className={styles.count}>
            {pluralize(doc.chunks.length, 'chunk')}
          </Chip>
        </button>
      </h2>
      {expanded && (
        <div id={regionId} role="region" aria-labelledby={headingId} className={styles.body}>
          <ol className={styles.chunks}>
            {doc.chunks.map((chunk) => {
              const { crumbs, body } = splitChunkText(chunk.text);
              // the first crumb repeats the document title, so the row shows the path below it
              const path = crumbs[0] === doc.title ? crumbs.slice(1) : crumbs;
              return (
                <li key={chunk.id} className={styles.chunk}>
                  <div className={styles.chunkMeta}>
                    <ChunkIdChip id={chunk.id} />
                    {path.length > 0 ? <Crumbs crumbs={path} /> : <span className={styles.overview}>Overview</span>}
                  </div>
                  <ChunkText text={body} />
                </li>
              );
            })}
          </ol>
        </div>
      )}
    </article>
  );
}
