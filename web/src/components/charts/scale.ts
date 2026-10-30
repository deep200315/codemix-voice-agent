/** Scale helpers for the inline SVG charts: a linear mapping, "nice" tick values and a text
 * width estimate. No canvas measuring: the fonts are known (Inter, JetBrains Mono), so a
 * per-character average is close enough to reserve space for labels. */

export interface LinearScale {
  /** Data value -> pixel position. */
  map: (value: number) => number;
  readonly domain: readonly [number, number];
  readonly range: readonly [number, number];
}

export function linearScale(domain: readonly [number, number], range: readonly [number, number]): LinearScale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  return {
    map: (value) => r0 + ((value - d0) / span) * (r1 - r0),
    domain,
    range,
  };
}

/** The tick step that gives about `count` ticks over `span`: 1, 2 or 5 times a power of ten. */
export function niceStep(span: number, count = 5): number {
  if (!(span > 0) || count < 1) return 1;
  const raw = span / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const residual = raw / magnitude;
  const factor = residual >= Math.sqrt(50) ? 10 : residual >= Math.sqrt(10) ? 5 : residual >= Math.sqrt(2) ? 2 : 1;
  return factor * magnitude;
}

function roundFloat(n: number): number {
  return Number(n.toPrecision(12));
}

/** `max` rounded up to the next tick step, so the axis ends on a clean number. */
export function niceMax(max: number, count = 5): number {
  if (!(max > 0)) return 1;
  const step = niceStep(max, count);
  return roundFloat(Math.ceil(max / step - 1e-9) * step);
}

/** Tick values from 0 to `max` (inclusive when `max` is a nice number). */
export function ticks(max: number, count = 5): number[] {
  if (!(max > 0)) return [0, 1];
  const step = niceStep(max, count);
  const out: number[] = [];
  for (let v = 0; v <= max + step * 1e-6; v += step) out.push(roundFloat(v));
  return out;
}

/** Approximate rendered width of `text` in px. Inter averages ~0.55 em per character,
 * JetBrains Mono is 0.6 em fixed. */
export function estimateTextWidth(text: string, fontSize = 12, mono = false): number {
  return text.length * fontSize * (mono ? 0.6 : 0.55);
}

/** Shortens `text` with an ellipsis so it fits in `maxWidth` px (by the estimate above). */
export function truncateToWidth(text: string, maxWidth: number, fontSize = 12, mono = false): string {
  if (estimateTextWidth(text, fontSize, mono) <= maxWidth) return text;
  const perChar = fontSize * (mono ? 0.6 : 0.55);
  const chars = Math.max(1, Math.floor(maxWidth / perChar) - 1);
  return `${text.slice(0, chars).trimEnd()}…`;
}

/** How many ticks fit without the labels colliding: one per ~80 px, between 2 and 6. */
export function tickCountFor(plotWidth: number): number {
  return Math.max(2, Math.min(6, Math.floor(plotWidth / 80)));
}
