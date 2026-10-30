import { type KeyboardEvent, type ReactNode, useId, useState } from 'react';

import { cx } from '@/lib/cx';
import { formatNumber } from '@/lib/format';

import { type ReferenceLine, ReferenceLines, XAxis } from './Axis';
import styles from './Chart.module.css';
import { ChartFrame } from './ChartFrame';
import { estimateTextWidth, linearScale, niceMax, tickCountFor, ticks as niceTicks, truncateToWidth } from './scale';
import { type BarTone, DEEMPHASIS_COLOR, MIN_ROW_HEIGHT, TONE_COLORS } from './series';
import { barPath } from './shapes';
import type { TooltipData, TooltipRow } from './Tooltip';

export interface BarDatum {
  key: string;
  /** Category label (a system, a stage, a feature). */
  label: string;
  /** `null` draws an empty row with a dash: the result exists but has no value. */
  value: number | null;
  /** Explicit CSS color (stage colors); otherwise the tone, the emphasis rule or the accent. */
  color?: string;
  /** Status coloring (drift over threshold); `color` wins when both are set. */
  tone?: BarTone;
  /** A per-row reference tick (this stage's budget). */
  marker?: number;
  markerLabel?: string;
  /** Extra tooltip rows (scoring WER, CER). */
  detail?: readonly TooltipRow[];
}

export interface BarChartProps {
  /** Accessible title: the SVG `<title>` and the table twin's caption. */
  title: string;
  description?: string;
  data: readonly BarDatum[];
  /** What the value is, for the tooltip and the table header (default "Value"). */
  valueLabel?: string;
  /** Formats values at the bar tips and in tooltips. */
  valueFormat?: (value: number) => string;
  /** Formats axis ticks (defaults to `valueFormat`). */
  tickFormat?: (value: number) => string;
  /** Fixes the axis end (`1` for ratios); otherwise the next nice number above the data. */
  domainMax?: number;
  /** Highlight this row in the accent and gray the others (the "emphasis" form). */
  emphasisKey?: string | null;
  references?: readonly ReferenceLine[];
  /** Row band height, at least 48px. */
  rowHeight?: number;
  /** Painted bar thickness inside the row (default 22). */
  barSize?: number;
  /** Values at the bar tips (default on; the tooltip and the table twin carry them anyway). */
  valueLabels?: boolean;
  caption?: ReactNode;
  className?: string;
}

const AXIS_H = 26;
const LABEL_FONT = 12.5;
const VALUE_FONT = 12;

/** A horizontal bar chart: one series, categories as rows, the value axis along the bottom.
 * Rows are the hover and keyboard targets; each shows a tooltip and is listed in a hidden
 * table so no number is hover-only. */
export function BarChart({
  title,
  description,
  data,
  valueLabel = 'Value',
  valueFormat = (v) => formatNumber(v),
  tickFormat,
  domainMax,
  emphasisKey = null,
  references = [],
  rowHeight = MIN_ROW_HEIGHT,
  barSize = 22,
  valueLabels = true,
  caption,
  className,
}: BarChartProps) {
  const id = useId().replace(/:/g, '');
  const [tip, setTip] = useState<TooltipData | null>(null);
  const formatTick = tickFormat ?? valueFormat;
  const band = Math.max(MIN_ROW_HEIGHT, rowHeight);
  const bar = Math.min(barSize, band - 8);

  const table = (
    <table className="sr-only">
      <caption>{title}</caption>
      <thead>
        <tr>
          <th scope="col">Category</th>
          <th scope="col">{valueLabel}</th>
          {data.some((d) => d.marker !== undefined) && <th scope="col">Reference</th>}
        </tr>
      </thead>
      <tbody>
        {data.map((d) => (
          <tr key={d.key}>
            <th scope="row">{d.label}</th>
            <td>{d.value === null ? '—' : valueFormat(d.value)}</td>
            {data.some((x) => x.marker !== undefined) && <td>{d.marker === undefined ? '—' : `${d.markerLabel ?? 'Reference'} ${valueFormat(d.marker)}`}</td>}
          </tr>
        ))}
      </tbody>
    </table>
  );

  return (
    <ChartFrame tooltip={tip} caption={caption} table={table} className={className}>
      {(width) => {
        if (data.length === 0) return <div className={styles.empty}>No data</div>;

        const padTop = references.length > 0 ? 24 : 6;
        const labelCol = Math.min(Math.max(...data.map((d) => estimateTextWidth(d.label, LABEL_FONT)), 48) + 14, Math.round(width * 0.42));
        const valueTexts = data.map((d) => (d.value === null ? '—' : valueFormat(d.value)));
        const valuePad = valueLabels ? Math.max(...valueTexts.map((t) => estimateTextWidth(t, VALUE_FONT, true))) + 12 : 10;
        const plotX0 = labelCol;
        const plotX1 = Math.max(plotX0 + 40, width - valuePad);
        const plotW = plotX1 - plotX0;
        const tickCount = tickCountFor(plotW);
        const maxValue = Math.max(0, ...data.map((d) => d.value ?? 0), ...data.map((d) => d.marker ?? 0), ...references.map((r) => r.value));
        const top = domainMax ?? niceMax(maxValue, tickCount);
        const scale = linearScale([0, top], [plotX0, plotX1]);
        const tickValues = niceTicks(top, tickCount);
        const plotBottom = padTop + data.length * band;
        const height = plotBottom + AXIS_H;

        const colorOf = (d: BarDatum): string => {
          if (d.color) return d.color;
          if (d.tone) return TONE_COLORS[d.tone];
          if (emphasisKey !== null) return d.key === emphasisKey ? TONE_COLORS.default : DEEMPHASIS_COLOR;
          return TONE_COLORS.default;
        };

        const tooltipFor = (d: BarDatum, valueText: string, y: number): TooltipData => {
          const rows: TooltipRow[] = [{ label: valueLabel, value: valueText, color: colorOf(d) }];
          if (d.marker !== undefined) rows.push({ label: d.markerLabel ?? 'Reference', value: valueFormat(d.marker) });
          if (d.detail) rows.push(...d.detail);
          return { x: d.value === null ? plotX0 : scale.map(Math.min(d.value, top)), y, title: d.label, rows };
        };

        return (
          <svg
            className={styles.svg}
            width={width}
            height={height}
            viewBox={`0 0 ${width} ${height}`}
            role="group"
            aria-labelledby={`${id}-title`}
            aria-describedby={description ? `${id}-desc` : undefined}
          >
            <title id={`${id}-title`}>{title}</title>
            {description && <desc id={`${id}-desc`}>{description}</desc>}
            <XAxis scale={scale} ticks={tickValues} top={padTop} bottom={plotBottom} format={formatTick} />
            {references.length > 0 && <ReferenceLines scale={scale} references={references} top={padTop} bottom={plotBottom} right={plotX1} />}
            {data.map((d, i) => {
              const y = padTop + i * band;
              const yBar = y + (band - bar) / 2;
              const center = y + band / 2;
              const valueText = valueTexts[i] ?? '—';
              const end = d.value === null ? plotX0 : scale.map(Math.min(Math.max(d.value, 0), top));
              const color = colorOf(d);
              const emphasised = emphasisKey === null || d.key === emphasisKey;
              const tooltip = tooltipFor(d, valueText, center);
              const label = truncateToWidth(d.label, labelCol - 14, LABEL_FONT);
              const ariaLabel = `${d.label}: ${valueText}${d.marker !== undefined ? ` (${d.markerLabel ?? 'reference'} ${valueFormat(d.marker)})` : ''}`;
              return (
                <g
                  key={d.key}
                  className={styles.row}
                  tabIndex={0}
                  aria-label={ariaLabel}
                  onPointerEnter={() => setTip(tooltip)}
                  onPointerLeave={() => setTip(null)}
                  onFocus={() => setTip(tooltip)}
                  onBlur={() => setTip(null)}
                  onKeyDown={(e: KeyboardEvent) => {
                    if (e.key === 'Escape') setTip(null);
                  }}
                >
                  <rect x={1} y={y + 1} width={Math.max(0, width - 2)} height={band - 2} rx={8} className={styles.rowBg} />
                  <text x={labelCol - 14} y={center} textAnchor="end" dominantBaseline="middle" className={cx(styles.label, emphasised && styles.labelStrong)}>
                    {label}
                    {label !== d.label && <title>{d.label}</title>}
                  </text>
                  {d.value !== null && d.value > 0 && <path d={barPath(plotX0, end, yBar, bar)} fill={color} className={styles.bar} />}
                  {d.marker !== undefined && (
                    <line x1={scale.map(Math.min(d.marker, top))} x2={scale.map(Math.min(d.marker, top))} y1={yBar - 4} y2={yBar + bar + 4} className={styles.marker} />
                  )}
                  {valueLabels && (
                    <text x={end + 8} y={center} dominantBaseline="middle" className={cx(styles.value, (d.value === null || !emphasised) && styles.valueFaint)}>
                      {valueText}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        );
      }}
    </ChartFrame>
  );
}
