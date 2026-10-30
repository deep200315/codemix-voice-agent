/** `GET /v1/configs` for the system picker and the start cards, with a retry. The previous
 * listing stays visible while a reload is in flight (the `loaded` dots refresh after the first
 * turn warms a pipeline up). */

import { useCallback, useEffect, useState } from 'react';

import { type ConfigListing, listConfigs } from '@/lib/api';

export interface ConfigsState {
  listing: ConfigListing | null;
  loading: boolean;
  error: unknown;
  reload: () => void;
}

export function useConfigs(): ConfigsState {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ attempt: number; listing: ConfigListing | null; error: unknown }>({ attempt: -1, listing: null, error: null });

  useEffect(() => {
    const controller = new AbortController();
    listConfigs({ signal: controller.signal })
      .then((listing) => setResult({ attempt, listing, error: null }))
      .catch((err: unknown) => {
        if (!controller.signal.aborted) setResult((prev) => ({ attempt, listing: prev.listing, error: err }));
      });
    return () => controller.abort();
  }, [attempt]);

  const reload = useCallback(() => setAttempt((n) => n + 1), []);
  return { listing: result.listing, loading: result.attempt !== attempt, error: result.attempt === attempt ? result.error : null, reload };
}
