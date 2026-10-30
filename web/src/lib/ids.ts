/** Client-side identifiers. The server accepts any non-empty `session_id`; it generates
 * `uuid4().hex` itself, so the console does the same (32 lowercase hex chars) and the call can
 * be opened later under `/calls/<session_id>`. */

function randomHex(nBytes: number): string {
  const bytes = new Uint8Array(nBytes);
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < nBytes; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

/** 32 hex characters, the same shape as the server's `uuid4().hex`. */
export function newSessionId(): string {
  return randomHex(16);
}

/** A short random id for client-only things (toasts, list keys). */
export function newLocalId(prefix = 'id'): string {
  return `${prefix}_${randomHex(4)}`;
}

/** The first `n` characters of an id for compact display (`shortId(sessionId)` -> "3f9a1c2e"). */
export function shortId(id: string, n = 8): string {
  return id.length <= n ? id : id.slice(0, n);
}
