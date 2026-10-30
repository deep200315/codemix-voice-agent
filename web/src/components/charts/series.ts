/** Colors the charts assign to series, in fixed order (web/DESIGN.md "Look"): the accent for
 * the headline series, then info blue, then two hues borrowed from the stage palette. The order
 * passes the dataviz palette validator's CVD and normal-vision separation checks on both
 * surfaces (only its lightness band fails, by design: the brand accent is light). Four is the
 * ceiling; a fifth series belongs in a table or a second chart, never a generated hue. Stage,
 * emotion and route colors (`lib/colors.ts`) are used instead where the series *are* those. */
export const SERIES_COLORS: readonly string[] = ['var(--accent)', 'var(--info)', 'var(--stage-route)', 'var(--stage-tts)'];

/** The gray every non-highlighted bar wears in an emphasis chart. */
export const DEEMPHASIS_COLOR = 'var(--text-faint)';

export const TONE_COLORS = {
  default: 'var(--accent)',
  ok: 'var(--ok)',
  warn: 'var(--warn)',
  danger: 'var(--danger)',
  muted: DEEMPHASIS_COLOR,
} as const;

export type BarTone = keyof typeof TONE_COLORS;

/** The color of series `i`; past the ceiling the last slot repeats rather than cycling. */
export function seriesColor(i: number): string {
  return SERIES_COLORS[Math.min(Math.max(i, 0), SERIES_COLORS.length - 1)] ?? 'var(--accent)';
}

/** The surface-gap and rounding specs every chart shares (dataviz "marks"). */
export const BAR_RADIUS = 4;
export const BAR_GAP = 2;
/** Rows are at least this tall (web/DESIGN.md "≥ 48px bars"): every bar is an easy hover and
 * touch target even though the painted mark inside the row stays thin. */
export const MIN_ROW_HEIGHT = 48;
