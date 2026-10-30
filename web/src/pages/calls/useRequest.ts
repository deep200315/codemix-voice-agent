import { useCallback, useEffect, useState } from 'react';

export interface RequestState<T> {
  /** The last response, kept while a newer request is in flight (see `stale`). */
  data: T | undefined;
  /** The failure of the latest request, if it failed. */
  error: unknown;
  /** A request for the current `run` is in flight. */
  loading: boolean;
  /** `data` came from an earlier `run` (a previous filter) or an earlier reload. */
  stale: boolean;
  /** Runs the request again with the same inputs. */
  reload: () => void;
}

interface Settled<T> {
  run: unknown;
  tick: number;
  data?: T;
  error?: unknown;
}

/** Fetches with `run` whenever its identity changes (memoise it with `useCallback` on the
 * request's inputs) and cancels the previous request through its `AbortSignal`. State is only
 * set from the promise callbacks, and the response remembers which `run` produced it, so
 * `loading` and `stale` are derived rather than toggled. */
export function useRequest<T>(run: (signal: AbortSignal) => Promise<T>): RequestState<T> {
  const [tick, setTick] = useState(0);
  const [settled, setSettled] = useState<Settled<T> | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    run(controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) setSettled({ run, tick, data });
      },
      (error: unknown) => {
        if (!controller.signal.aborted) setSettled({ run, tick, error });
      },
    );
    return () => controller.abort();
  }, [run, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);

  const current = settled !== null && settled.run === run && settled.tick === tick;
  return {
    data: settled?.data,
    error: current ? settled.error : undefined,
    loading: !current,
    stale: !current && settled?.data !== undefined,
    reload,
  };
}
