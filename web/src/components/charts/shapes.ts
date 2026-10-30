import { BAR_RADIUS } from './series';

/** Path of a horizontal bar from `x0` to `x1`: square at the baseline, 4px rounded at the data
 * end (dataviz "marks"). Empty for a zero-width bar so nothing is drawn. */
export function barPath(x0: number, x1: number, y: number, h: number, radius = BAR_RADIUS): string {
  const w = Math.max(0, x1 - x0);
  if (w <= 0 || h <= 0) return '';
  const r = Math.min(radius, w, h / 2);
  return `M${x0} ${y}h${w - r}a${r} ${r} 0 0 1 ${r} ${r}v${h - 2 * r}a${r} ${r} 0 0 1 -${r} ${r}h-${w - r}z`;
}

/** Fully rounded bar (both ends), for the clip of a stacked row. */
export function roundedRectPath(x: number, y: number, w: number, h: number, radius = BAR_RADIUS): string {
  if (w <= 0 || h <= 0) return '';
  const r = Math.min(radius, w / 2, h / 2);
  return `M${x + r} ${y}h${w - 2 * r}a${r} ${r} 0 0 1 ${r} ${r}v${h - 2 * r}a${r} ${r} 0 0 1 -${r} ${r}h-${w - 2 * r}a${r} ${r} 0 0 1 -${r} -${r}v-${h - 2 * r}a${r} ${r} 0 0 1 ${r} -${r}z`;
}
