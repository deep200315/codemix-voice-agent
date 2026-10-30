/** Chunk text for citation popovers and the Retrieval tab, from `GET /v1/kb?ids=`. A small
 * module-level cache means a chunk is fetched once per page load however many chips show it;
 * ids the server skips are remembered as `null` ("not in the knowledge base"). */

import { useCallback, useEffect, useMemo, useState } from 'react';

import { type Chunk, getChunks } from '@/lib/api';

export type ChunkMap = Record<string, Chunk | null>;

const SEP = '\u0000';
const cache = new Map<string, Chunk | null>();

function cacheKey(config: string | undefined, id: string): string {
  return `${config ?? ''}${SEP}${id}`;
}

/** Every id from the cache, or `null` as soon as one is missing. */
function fromCache(ids: readonly string[], config: string | undefined): ChunkMap | null {
  const out: ChunkMap = {};
  for (const id of ids) {
    const hit = cache.get(cacheKey(config, id));
    if (hit === undefined) return null;
    out[id] = hit;
  }
  return out;
}

/** Resolves `ids` to chunks, requesting only the ones not seen yet. */
export async function loadChunks(ids: readonly string[], config?: string, signal?: AbortSignal): Promise<ChunkMap> {
  const missing = ids.filter((id) => !cache.has(cacheKey(config, id)));
  if (missing.length) {
    const found = await getChunks(missing, { config }, { signal });
    for (const chunk of found) cache.set(cacheKey(config, chunk.id), chunk);
    for (const id of missing) if (!cache.has(cacheKey(config, id))) cache.set(cacheKey(config, id), null);
  }
  const out: ChunkMap = {};
  for (const id of ids) out[id] = cache.get(cacheKey(config, id)) ?? null;
  return out;
}

export interface ChunkLookup {
  /** Chunk per id once loaded; `null` for ids the server does not know. Empty while loading. */
  chunks: ChunkMap;
  loading: boolean;
  error: unknown;
  retry: () => void;
}

/** The chunks for `ids` on `config` (the server default when unset). `enabled` false defers
 * the request (a popover that is not open yet). */
export function useChunks(ids: readonly string[], config: string | undefined, enabled = true): ChunkLookup {
  const idsKey = ids.join(SEP);
  const list = useMemo(() => (idsKey ? idsKey.split(SEP) : []), [idsKey]);
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ key: string; chunks: ChunkMap | null; error: unknown }>({ key: '', chunks: null, error: null });
  const key = `${config ?? ''}|${attempt}|${idsKey}`;

  const chunks = (result.key === key && result.chunks) || fromCache(list, config);
  const error = result.key === key ? result.error : null;
  const loading = enabled && list.length > 0 && chunks === null && error === null;

  useEffect(() => {
    if (!enabled || list.length === 0 || fromCache(list, config) !== null) return;
    const controller = new AbortController();
    loadChunks(list, config, controller.signal)
      .then((map) => setResult({ key, chunks: map, error: null }))
      .catch((err: unknown) => {
        if (!controller.signal.aborted) setResult({ key, chunks: null, error: err });
      });
    return () => controller.abort();
  }, [enabled, list, config, key]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return { chunks: chunks ?? {}, loading, error, retry };
}
