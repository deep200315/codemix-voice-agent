import type { ReactNode } from 'react';

import styles from './ChunkText.module.css';

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/** Wraps every occurrence of a term that starts a word (case-insensitive, so `fee` also marks
 * `Fees`) in a `<mark>`. Returns the text untouched when nothing matches. */
export function highlight(text: string, terms: readonly string[]): ReactNode {
  if (terms.length === 0 || !text) return text;
  const pattern = new RegExp(`(?<![\\p{L}\\p{N}])(?:${terms.map(escapeRegExp).join('|')})`, 'giu');
  const out: ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    const start = match.index;
    if (start > last) out.push(text.slice(last, start));
    out.push(
      <mark key={start} className={styles.mark}>
        {match[0]}
      </mark>,
    );
    last = start + match[0].length;
  }
  if (last === 0) return text;
  if (last < text.length) out.push(text.slice(last));
  return out;
}
