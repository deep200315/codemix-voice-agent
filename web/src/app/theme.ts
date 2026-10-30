/** Theme preference: `dark` (the product default), `light`, or `system` (follow the OS via
 * `prefers-color-scheme`). Stored in localStorage and applied as `<html data-theme>`; index.html
 * applies it before the first paint from the same key. */

import { useCallback, useSyncExternalStore } from 'react';

export type ThemePreference = 'dark' | 'light' | 'system';

const STORAGE_KEY = 'codemix.theme';
const listeners = new Set<() => void>();

function storage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

function read(): ThemePreference {
  try {
    const v = storage()?.getItem(STORAGE_KEY);
    return v === 'light' || v === 'dark' ? v : 'system';
  } catch {
    return 'system';
  }
}

function apply(pref: ThemePreference): void {
  const root = document.documentElement;
  if (pref === 'system') delete root.dataset.theme;
  else root.dataset.theme = pref;
}

export function getTheme(): ThemePreference {
  return read();
}

export function setTheme(pref: ThemePreference): void {
  try {
    if (pref === 'system') storage()?.removeItem(STORAGE_KEY);
    else storage()?.setItem(STORAGE_KEY, pref);
  } catch {
    // private mode: the preference lives for this page load only
  }
  apply(pref);
  for (const fn of listeners) fn();
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

/** The theme actually in effect, resolving `system` through `matchMedia`. */
export function resolvedTheme(pref: ThemePreference = read()): 'dark' | 'light' {
  if (pref !== 'system') return pref;
  if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
    return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }
  return 'dark';
}

export function useTheme(): [ThemePreference, (pref: ThemePreference) => void] {
  const pref = useSyncExternalStore(subscribe, read, () => 'dark' as const);
  const set = useCallback((next: ThemePreference) => setTheme(next), []);
  return [pref, set];
}
