/** Pure helpers behind the knowledge page: chunks grouped into their source documents, the
 * heading path split from a chunk's text, query terms for highlighting and the relative score
 * the result bars draw. No React, no network, so it is unit-tested directly. */

import { ApiError, type Chunk, isNetworkError } from '@/lib/api';

/** One source document of the scenario's KB with its chunks, in KB order. */
export interface KbDocument {
  /** The `source` its chunks share (`kb/late_fees.md`), or the doc id when a chunk has none. */
  source: string;
  /** The `<doc>` part of the chunk ids (`late_fees`). */
  docId: string;
  /** The H1 the chunks sit under when they agree on one, else the doc id made readable. */
  title: string;
  /** Section headings in order: the last crumb of every heading path below the title. */
  sections: string[];
  chunks: Chunk[];
}

/** The heading path (`["Late fees", "Grace period"]`) and the body of one chunk. */
export interface ChunkParts {
  crumbs: string[];
  body: string;
}

const HEADING_SEP = ' > ';
const MAX_HEADING_CHARS = 120;
const MAX_TERMS = 12;

/** `<doc>` from `<doc>#<n>`; the whole id when it has no `#`. */
export function docIdOf(id: string): string {
  const hash = id.lastIndexOf('#');
  return hash > 0 ? id.slice(0, hash) : id;
}

/** A heading path is one short line that does not end like a sentence. */
function looksLikeHeading(line: string): boolean {
  if (!line || line.includes('\n') || line.length > MAX_HEADING_CHARS) return false;
  if (line.includes(HEADING_SEP)) return true;
  return !/[.!?,;:]$/.test(line);
}

/** Splits the chunker's `"<heading path>\n\n<body>"` layout (components/rag/chunker.py). A
 * chunk without a recognisable heading keeps all of its text as the body, so nothing is lost. */
export function splitChunkText(text: string): ChunkParts {
  const trimmed = text.trim();
  const brk = trimmed.indexOf('\n\n');
  if (brk < 0) return { crumbs: [], body: trimmed };
  const first = trimmed.slice(0, brk).trim();
  const rest = trimmed.slice(brk + 2).trim();
  if (!rest || !looksLikeHeading(first)) return { crumbs: [], body: trimmed };
  return { crumbs: first.split(HEADING_SEP).map((s) => s.trim()).filter(Boolean), body: rest };
}

/** `wrong_debit-disputes` -> `Wrong debit disputes`; nested doc ids keep only the last part. */
export function humanizeDocId(docId: string): string {
  const name = docId.split('/').pop() ?? docId;
  const words = name.replace(/[_-]+/g, ' ').trim();
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : docId;
}

function buildDocument(source: string, chunks: Chunk[]): KbDocument {
  const docId = docIdOf(chunks[0]?.id ?? source);
  const titleVotes = new Map<string, number>();
  const sections: string[] = [];
  for (const chunk of chunks) {
    const [first, ...rest] = splitChunkText(chunk.text).crumbs;
    if (first) titleVotes.set(first, (titleVotes.get(first) ?? 0) + 1);
    const last = rest[rest.length - 1];
    if (last && !sections.includes(last)) sections.push(last);
  }
  let title = '';
  let best = 0;
  for (const [candidate, votes] of titleVotes) {
    if (votes > best) {
      title = candidate;
      best = votes;
    }
  }
  return { source, docId, title: title || humanizeDocId(docId), sections, chunks };
}

/** Groups chunks by source document in the order they arrive (KB order from the server). The
 * title is the first crumb most chunks share; `sections` follow the chunks' order. */
export function groupChunks(chunks: readonly Chunk[]): KbDocument[] {
  const groups = new Map<string, Chunk[]>();
  for (const chunk of chunks) {
    const key = chunk.source || docIdOf(chunk.id);
    const list = groups.get(key);
    if (list) list.push(chunk);
    else groups.set(key, [chunk]);
  }
  return Array.from(groups, ([source, list]) => buildDocument(source, list));
}

/** Words worth highlighting in results: lowercase, three or more characters, no duplicates. */
export function queryTerms(query: string): string[] {
  const terms = new Set<string>();
  for (const raw of query.toLowerCase().split(/[^\p{L}\p{N}]+/u)) {
    if (raw.length >= 3) terms.add(raw);
    if (terms.size >= MAX_TERMS) break;
  }
  return [...terms];
}

/** The best score of a ranked result list, `null` when nothing is scored. */
export function bestScore(chunks: readonly Chunk[]): number | null {
  let best: number | null = null;
  for (const chunk of chunks) {
    if (chunk.score !== null && Number.isFinite(chunk.score) && (best === null || chunk.score > best)) best = chunk.score;
  }
  return best;
}

/** Bar length in [0, 1] for `score` against the best score of the same result set; negative
 * similarities and a non-positive best collapse to an empty bar. */
export function relativeScore(score: number | null | undefined, best: number | null | undefined): number {
  if (score === null || score === undefined || best === null || best === undefined) return 0;
  if (!Number.isFinite(score) || !Number.isFinite(best) || best <= 0) return 0;
  return Math.max(0, Math.min(1, score / best));
}

/** One line for an inline error state: the server's `detail`, else the error's message. */
export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.detail;
  if (isNetworkError(err)) return 'The server is unreachable.';
  if (err instanceof Error) return err.message;
  return err ? String(err) : 'Unknown error';
}
