import { useCallback, useEffect, useState } from 'react';

export interface Resource<T> {
  /** `idle` while `key` is null, `loading` until the first answer for the key, then `ready` or
   * `error`. */
  status: 'idle' | 'loading' | 'ready' | 'error';
  /** The answer for the current key; with `keepWithin`, the last answer while a new key loads. */
  data: T | null;
  error: unknown;
  /** A request for the current key is in flight. */
  loading: boolean;
  /** Fetches the current key again (after an error, or to refresh). */
  reload: () => void;
}

type Settled<T> = { stamp: string; within?: string; ok: true; data: T } | { stamp: string; ok: false; error: unknown };

/** Runs `load(signal)` whenever `key` changes (or `reload()` is called), aborts the request a
 * newer key supersedes and ignores answers that arrive after that. `key === null` loads
 * nothing. The loading state is derived by comparing keys, never set in an effect, so the
 * caller gets a consistent picture in the same render the key changes. `load` must be stable
 * for a given key (wrap it in `useCallback` with the same inputs the key is built from).
 *
 * With `keepWithin`, the previous answer stays in `data` while the next key loads, but only
 * when it was loaded under the same `keepWithin` token (search results of the same system,
 * say), so a stale answer from elsewhere never shows up as the current one. */
export function useResource<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>, keepWithin?: string): Resource<T> {
  const [attempt, setAttempt] = useState(0);
  const [settled, setSettled] = useState<Settled<T> | null>(null);
  const stamp = key === null ? null : `${attempt}:${key}`;

  useEffect(() => {
    if (stamp === null) return;
    const controller = new AbortController();
    void load(controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) setSettled({ stamp, within: keepWithin, ok: true, data });
      },
      (error: unknown) => {
        if (!controller.signal.aborted) setSettled({ stamp, ok: false, error });
      },
    );
    return () => controller.abort();
  }, [stamp, load, keepWithin]);

  const reload = useCallback(() => setAttempt((n) => n + 1), []);

  const current = settled !== null && settled.stamp === stamp ? settled : null;
  let status: Resource<T>['status'] = 'idle';
  if (stamp !== null) status = current === null ? 'loading' : current.ok ? 'ready' : 'error';

  let data: T | null = null;
  if (current?.ok) data = current.data;
  else if (keepWithin !== undefined && status === 'loading' && settled?.ok && settled.within === keepWithin) data = settled.data;

  return { status, data, error: current !== null && !current.ok ? current.error : null, loading: status === 'loading', reload };
}
