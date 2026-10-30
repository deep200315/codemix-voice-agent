/** Hand-written inline SVG charts (web/DESIGN.md "Evaluations"): no chart library, tokens
 * only, consistent axes, hover and keyboard tooltips, and a hidden table twin per chart. */

export { type ReferenceLine } from './Axis';
export { type BarChartProps, type BarDatum, BarChart } from './BarChart';
export { type GroupedBarChartProps, type GroupedCategory, type GroupedSeries, GroupedBarChart } from './GroupedBarChart';
export { Legend, type LegendItem } from './Legend';
export { type BarTone, DEEMPHASIS_COLOR, MIN_ROW_HEIGHT, SERIES_COLORS, seriesColor, TONE_COLORS } from './series';
export { type StackedBarProps, type StackRow, type StackSeries, StackedBar } from './StackedBar';
export { type TooltipRow } from './Tooltip';
