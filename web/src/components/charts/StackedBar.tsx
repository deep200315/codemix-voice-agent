import { type KeyboardEvent, type ReactNode, useId, useState } from 'react';

import { cx } from '@/lib/cx';
import { formatNumber, formatPercent } from '@/lib/format';

import styles from './Chart.module.css';
import { ChartFrame } from './ChartFrame';
import type { LegendItem } from './Legend';
import { estimateTextWidth, truncateToWidth } from './scale';
import { BAR_GAP, MIN_ROW_HEIGHT } from './series';
import { roundedRectPath } from './shapes';
import type { TooltipData } from './Tooltip';

export interface StackSeries {
  key: string;
  label: string;
  /** CSS color; stacked segments are the one place semantic palettes (emotion, route) belong. */
  color: string;
}

export interface StackRow {
  key: string;
  label: string;
  /** Series key -> count or share; missing series are zero. */
  values: Readonly<Record<string, number | undefined>>;
  /** Tooltip footnote (the row's n). */
  note?: string;
}

export interface StackedBarProps {
  title: string;
  description?: string;
  series: readonly StackSeries[];
  rows: readonly StackRow[];
  /** `share` (default): every row fills the width and segments show their share of the row.
   * `absolute`: rows share one scale, so bar length is the row total. */
  mode?: 'share' | 'absolute';
  /** Formats raw values in tooltips and the legend (default `formatNumber`). */
  valueFormat?: (value: number) => string;
  /** Share labels inside segments wide enough to hold them. Only turn this on with fills that
   * `inkColor` reads on in both themes (the state and route colors do). */
  showLabels?: boolean;
  inkColor?: string;
  /** For table cells: no row labels, no legend, a 14px bar. */
  compact?: boolean;
  barSize?: number;
  rowHeight?: number;
  /** Legend under the chart (default on unless `compact`). */
  legend?: boolean;
  caption?: ReactNode;
  className?: string;
}

const LABEL_FONT = 12.5;
const INLINE_FONT = 11;

/** One or more horizontal part-to-whole bars with a 2px surface gap between segments. Each row
 * is a hover and keyboard target whose tooltip lists every segment. */
export function StackedBar({
  title,
  description,
  series,
  rows,
  mode = 'share',
  valueFormat = (v) => formatNumber(v, 0),
  showLabels = false,
  inkColor = 'var(--accent-ink)',
  compact = false,
  barSize,
  rowHeight,
  legend,
  caption,
  className,
}: StackedBarProps) {
  const id = useId().replace(/:/g, '');
  const [tip, setTip] = useState<TooltipData | null>(null);
  const bar = barSize ?? (compact ? 14 : 22);
  const band = compact ? Math.max(bar + 4, rowHeight ?? 0) : Math.max(MIN_ROW_HEIGHT, rowHeight ?? 0);
  const showLegend = legend ?? !compact;

  const totals = rows.map((r) => series.reduce((sum, s) => sum + Math.max(0, r.values[s.key] ?? 0), 0));
  const grandMax = Math.max(0, ...totals);
  const legendItems: LegendItem[] = series.map((s) => {
    const sum = rows.reduce((acc, r) => acc + Math.max(0, r.values[s.key] ?? 0), 0);
    const total = totals.reduce((a, b) => a + b, 0);
    return { key: s.key, label: s.label, color: s.color, value: rows.length === 1 && total > 0 ? formatPercent(sum / total, 0) : undefined };
  });

  // A compact bar sits inside a table cell already; nesting a second table there would only
  // add noise. Its row keeps an `aria-label` with every share.
  const table = compact ? undefined : (
    <table className="sr-only">
      <caption>{title}</caption>
      <thead>
        <tr>
          <th scope="col">Row</th>
          {series.map((s) => (
            <th key={s.key} scope="col">
              {s.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={r.key}>
            <th scope="row">{r.label}</th>
            {series.map((s) => {
              const v = Math.max(0, r.values[s.key] ?? 0);
              const total = totals[i] ?? 0;
              return <td key={s.key}>{total > 0 ? `${valueFormat(v)} (${formatPercent(v / total, 0)})` : valueFormat(v)}</td>;
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );

  return (
    <ChartFrame tooltip={tip} legend={showLegend ? legendItems : undefined} caption={caption} table={table} className={className}>
      {(width) => {
        if (rows.length === 0 || series.length === 0) return <div className={styles.empty}>No data</div>;

        const labelCol = compact ? 0 : Math.min(Math.max(...rows.map((r) => estimateTextWidth(r.label, LABEL_FONT)), 48) + 14, Math.round(width * 0.42));
        const totalPad = mode === 'absolute' ? Math.max(...totals.map((t) => estimateTextWidth(valueFormat(t), 12, true))) + 12 : 0;
        const plotX0 = labelCol;
        const plotX1 = Math.max(plotX0 + 24, width - totalPad);
        const plotW = plotX1 - plotX0;
        const height = rows.length * band;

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
            {rows.map((r, i) => {
              const total = totals[i] ?? 0;
              const y = i * band;
              const yBar = y + (band - bar) / 2;
              const center = y + band / 2;
              const rowW = mode === 'share' || grandMax === 0 ? plotW : (plotW * total) / grandMax;
              const present = series.filter((s) => (r.values[s.key] ?? 0) > 0);
              const gaps = Math.max(0, present.length - 1) * BAR_GAP;
              const usable = Math.max(0, rowW - gaps);
              let x = plotX0;
              const segments = present.map((s) => {
                const v = Math.max(0, r.values[s.key] ?? 0);
                const w = total > 0 ? (usable * v) / total : 0;
                const seg = { series: s, value: v, share: total > 0 ? v / total : 0, x, w };
                x += w + BAR_GAP;
                return seg;
              });
              const clipId = `${id}-clip-${i}`;
              const tooltip: TooltipData = {
                x: plotX0 + rowW,
                y: center,
                title: r.label,
                rows: series.map((s) => {
                  const v = Math.max(0, r.values[s.key] ?? 0);
                  return { label: s.label, value: total > 0 ? `${valueFormat(v)} · ${formatPercent(v / total, 0)}` : valueFormat(v), color: s.color };
                }),
                note: r.note ?? (mode === 'absolute' ? `Total ${valueFormat(total)}` : undefined),
              };
              const label = compact ? '' : truncateToWidth(r.label, labelCol - 14, LABEL_FONT);
              const ariaLabel = `${r.label}: ${series.map((s) => `${s.label} ${total > 0 ? formatPercent(Math.max(0, r.values[s.key] ?? 0) / total, 0) : valueFormat(0)}`).join(', ')}`;
              return (
                <g
                  key={r.key}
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
                  {!compact && <rect x={1} y={y + 1} width={Math.max(0, width - 2)} height={band - 2} rx={8} className={styles.rowBg} />}
                  {!compact && (
                    <text x={labelCol - 14} y={center} textAnchor="end" dominantBaseline="middle" className={cx(styles.label, styles.labelStrong)}>
                      {label}
                      {label !== r.label && <title>{r.label}</title>}
                    </text>
                  )}
                  <clipPath id={clipId}>
                    <path d={roundedRectPath(plotX0, yBar, Math.max(rowW, 0), bar)} />
                  </clipPath>
                  <g clipPath={`url(#${clipId})`}>
                    {total === 0 && <rect x={plotX0} y={yBar} width={rowW} height={bar} fill="var(--surface-2)" />}
                    {segments.map((seg) => (
                      <rect key={seg.series.key} x={seg.x} y={yBar} width={seg.w} height={bar} fill={seg.series.color} className={styles.segment} />
                    ))}
                  </g>
                  {showLabels &&
                    segments.map((seg) => {
                      const text = formatPercent(seg.share, 0);
                      if (estimateTextWidth(text, INLINE_FONT, true) + 12 > seg.w) return null;
                      return (
                        <text key={`${seg.series.key}-label`} x={seg.x + seg.w / 2} y={center} textAnchor="middle" dominantBaseline="middle" fill={inkColor} className={styles.inlineLabel}>
                          {text}
                        </text>
                      );
                    })}
                  {mode === 'absolute' && (
                    <text x={plotX0 + rowW + 8} y={center} dominantBaseline="middle" className={styles.value}>
                      {valueFormat(total)}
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
