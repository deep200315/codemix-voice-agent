import { useMemo, useSyncExternalStore } from 'react';

const noop = () => {};

/** `true` while `query` matches, re-rendering on change; `false` where `matchMedia` is missing
 * (jsdom), so tests see the wide layout. */
export function useMediaQuery(query: string): boolean {
  const store = useMemo(() => {
    const supported = typeof window !== 'undefined' && typeof window.matchMedia === 'function';
    return {
      subscribe: (onChange: () => void) => {
        if (!supported) return noop;
        const list = window.matchMedia(query);
        list.addEventListener('change', onChange);
        return () => list.removeEventListener('change', onChange);
      },
      getSnapshot: () => (supported ? window.matchMedia(query).matches : false),
    };
  }, [query]);
  return useSyncExternalStore(store.subscribe, store.getSnapshot, () => false);
}
