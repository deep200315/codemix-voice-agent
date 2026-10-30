/** App-wide state that more than one page reads: the selected system (config). Tiny external
 * store, persisted in localStorage, read with `useSyncExternalStore`. Pages own everything else. */

import { useCallback, useSyncExternalStore } from 'react';

const CONFIG_KEY = 'codemix.config';
const listeners = new Set<() => void>();

function storage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

function readStored(key: string): string | null {
  try {
    return storage()?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

function writeStored(key: string, value: string | null): void {
  try {
    if (value === null) storage()?.removeItem(key);
    else storage()?.setItem(key, value);
  } catch {
    // storage unavailable: keep the in-memory value
  }
}

let selectedConfig: string | null = readStored(CONFIG_KEY);

function notify(): void {
  for (const fn of listeners) fn();
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

/** The selected system's name, or `null` until a page picks one (then the server's default). */
export function getSelectedConfig(): string | null {
  return selectedConfig;
}

export function setSelectedConfig(name: string | null): void {
  if (name === selectedConfig) return;
  selectedConfig = name;
  writeStored(CONFIG_KEY, name);
  notify();
}

/** `[selected, setSelected]` for the system picker; the sidebar footer shows the same value. */
export function useSelectedConfig(): [string | null, (name: string | null) => void] {
  const value = useSyncExternalStore(subscribe, getSelectedConfig, () => null);
  const set = useCallback((name: string | null) => setSelectedConfig(name), []);
  return [value, set];
}
