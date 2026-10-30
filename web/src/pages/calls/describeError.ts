import { ApiError, isNetworkError } from '@/lib/api';

/** One sentence for an inline error state; the toast carries the raw detail. */
export function describeError(err: unknown): string {
  if (isNetworkError(err)) return 'The server did not answer. Is `codemix serve` running?';
  if (err instanceof ApiError) return err.status === 404 ? err.detail : `The server answered ${err.status}: ${err.detail}`;
  if (err instanceof Error) return err.message;
  return 'Something went wrong.';
}
