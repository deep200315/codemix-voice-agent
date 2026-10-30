import { type RefObject, useEffect, useRef, useState } from 'react';

export interface Measure<T extends HTMLElement> {
  ref: RefObject<T>;
  /** The element's width in px; `fallback` until the first observation (and always where
   * `ResizeObserver` does not exist, e.g. jsdom). */
  width: number;
  /** `false` only in the browser before the first observation, so a chart can stay hidden for
   * that one frame instead of painting at the fallback width and then jumping. */
  measured: boolean;
}

const hasResizeObserver = typeof ResizeObserver !== 'undefined';

/** Tracks an element's width with a `ResizeObserver`. The charts draw at 1 SVG unit = 1 px
 * so text never scales; this is what tells them how wide to draw. */
export function useMeasure<T extends HTMLElement>(fallback = 640): Measure<T> {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState<number | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el || !hasResizeObserver) return;
    // The observer reports the initial size on `observe`, so no synchronous read is needed.
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const next = Math.round(entry.contentRect.width);
      if (next > 0) setWidth(next);
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return { ref, width: width ?? fallback, measured: width !== null || !hasResizeObserver };
}
