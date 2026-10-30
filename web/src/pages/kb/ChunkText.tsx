import { useId, useState } from 'react';

import { Button } from '@/components/Button/Button';
import { cx } from '@/lib/cx';

import styles from './ChunkText.module.css';
import { highlight } from './highlight';

/** Texts longer than this get the clamp (about four lines at 76ch). */
const CLAMP_CHARS = 280;

export interface ChunkTextProps {
  /** The chunk body (without its heading path). Paragraph breaks are kept. */
  text: string;
  /** Query words to mark (`queryTerms`). */
  terms?: readonly string[];
  /** Clamp long text to a few lines behind a "Show more" toggle (search results). */
  clamp?: boolean;
  className?: string;
}

/** A chunk's text as the KB has it: pre-wrapped paragraphs, optional highlights, optional clamp. */
export function ChunkText({ text, terms = [], clamp = false, className }: ChunkTextProps) {
  const id = useId();
  const [expanded, setExpanded] = useState(false);
  const clampable = clamp && text.length > CLAMP_CHARS;
  return (
    <div className={cx(styles.root, className)}>
      <p id={id} className={cx(styles.text, clampable && !expanded && styles.clamped)}>
        {highlight(text, terms)}
      </p>
      {clampable && (
        <Button variant="ghost" size="sm" className={styles.toggle} aria-expanded={expanded} aria-controls={id} onClick={() => setExpanded((v) => !v)}>
          {expanded ? 'Show less' : 'Show more'}
        </Button>
      )}
    </div>
  );
}
