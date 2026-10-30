import { useEffect, useState } from 'react';

/** Milliseconds since `startedAt` (a `performance.now()` stamp), re-rendering every `tickMs`;
 * 0 while `startedAt` is null. The composer shows it next to the mic while recording. */
export function useElapsedMs(startedAt: number | null, tickMs = 100): number {
  const [now, setNow] = useState<number | null>(null);

  useEffect(() => {
    if (startedAt === null) return;
    const id = setInterval(() => setNow(performance.now()), tickMs);
    return () => clearInterval(id);
  }, [startedAt, tickMs]);

  return startedAt !== null && now !== null && now > startedAt ? now - startedAt : 0;
}
