import { type KeyboardEvent, type ReactNode, useId, useState } from 'react';

import { cx } from '@/lib/cx';
import { formatNumber } from '@/lib/format';

import { type ReferenceLine, ReferenceLines, XAxis } from './Axis';
import styles from './Chart.module.css';
import { ChartFrame } from './ChartFrame';
import type { LegendItem } from './Legend';
import { estimateTextWidth, linearScale, niceMax, tickCountFor, ticks as niceTicks, truncateToWidth } from './scale';
import { BAR_GAP, MIN_ROW_HEIGHT, seriesColor } from './series';
import { barPath } from './shapes';
import type { TooltipData } from './Tooltip';

export interface GroupedSeries {
  key: string;
  label: string;
  /** Overrides the fixed series order color (a gray baseline next to an accent candidate). */
  color?: string;
}

export interface GroupedCategory {
  key: string;
  label: string;
  /** Series key -> value; a missing or `null` series draws nothing for that bar. */
  values: Readonly<Record<string, number | null | undefined>>;
  /** Tooltip footnote for this category (sample sizes). */
  note?: string;
}

export interface GroupedBarChartProps {
  title: string;
  description?: string;
  /** At most four; colors follow this order and never change with filtering. */
  series: readonly GroupedSeries[];
  categories: readonly GroupedCategory[];
  valueFormat?: (value: number) => string;
  tickFormat?: (value: number) => string;
  domainMax?: number;
  references?: readonly ReferenceLine[];
  /** Thickness of each bar (default 14); the row grows to fit the group, at least 48px. */
  barSize?: number;
  /** Values at every bar tip (default on). */
  valueLabels?: boolean;
  caption?: ReactNode;
  className?: string;
}

const AXIS_H = 26;
const LABEL_FONT = 12.5;
const VALUE_FONT = 11;
const GROUP_PAD = 16;

/** Horizontal grouped bars: one row per category, one thin bar per series inside it, a 2px
 * surface gap between them, a legend always, and one tooltip per row listing every series. */
export function GroupedBarChart({
  title,
  description,
  series,
  categories,
  valueFormat = (v) => formatNumber(v),
  tickFormat,
  domainMax,
  references = [],
  barSize = 14,
  valueLabels = true,
  caption,
  className,
}: GroupedBarChartProps) {
  const id = useId().replace(/:/g, '');
  const [tip, setTip] = useState<TooltipData | null>(null);
  const formatTick = tickFormat ?? valueFormat;
  const colors = series.map((s, i) => s.color ?? seriesColor(i));
  const legend: LegendItem[] = series.map((s, i) => ({ key: s.key, label: s.label, color: colors[i] ?? seriesColor(i) }));
  const groupH = series.length * barSize + Math.max(0, series.length - 1) * BAR_GAP;
  const band = Math.max(MIN_ROW_HEIGHT, groupH + GROUP_PAD);

  const valueOf = (c: GroupedCategory, s: GroupedSeries): number | null => {
    const v = c.values[s.key];
    return typeof v === 'number' && Number.isFinite(v) ? v : null;
  };
  const text = (v: number | null) => (v === null ? '—' : valueFormat(v));

  const table = (
    <table className="sr-only">
      <caption>{title}</caption>
      <thead>
        <tr>
          <th scope="col">Category</th>
          {series.map((s) => (
            <th key={s.key} scope="col">
              {s.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {categories.map((c) => (
          <tr key={c.key}>
            <th scope="row">{c.label}</th>
            {series.map((s) => (
              <td key={s.key}>{text(valueOf(c, s))}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );

  return (
    <ChartFrame tooltip={tip} legend={legend} caption={caption} table={table} className={className}>
      {(width) => {
        if (categories.length === 0 || series.length === 0) return <div className={styles.empty}>No data</div>;

        const padTop = references.length > 0 ? 24 : 6;
        const labelCol = Math.min(Math.max(...categories.map((c) => estimateTextWidth(c.label, LABEL_FONT)), 48) + 14, Math.round(width * 0.42));
        const allTexts = categories.flatMap((c) => series.map((s) => text(valueOf(c, s))));
        const valuePad = valueLabels ? Math.max(...allTexts.map((t) => estimateTextWidth(t, VALUE_FONT, true))) + 12 : 10;
        const plotX0 = labelCol;
        const plotX1 = Math.max(plotX0 + 40, width - valuePad);
        const plotW = plotX1 - plotX0;
        const tickCount = tickCountFor(plotW);
        const maxValue = Math.max(0, ...categories.flatMap((c) => series.map((s) => valueOf(c, s) ?? 0)), ...references.map((r) => r.value));
        const top = domainMax ?? niceMax(maxValue, tickCount);
        const scale = linearScale([0, top], [plotX0, plotX1]);
        const tickValues = niceTicks(top, tickCount);
        const plotBottom = padTop + categories.length * band;
        const height = plotBottom + AXIS_H;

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
            {categories.map((c, i) => {
              const y = padTop + i * band;
              const groupTop = y + (band - groupH) / 2;
              const center = y + band / 2;
              const values = series.map((s) => valueOf(c, s));
              const maxEnd = Math.max(plotX0, ...values.map((v) => (v === null ? plotX0 : scale.map(Math.min(Math.max(v, 0), top)))));
              const tooltip: TooltipData = {
                x: maxEnd,
                y: center,
                title: c.label,
                rows: series.map((s, j) => ({ label: s.label, value: text(values[j] ?? null), color: colors[j] })),
                note: c.note,
              };
              const label = truncateToWidth(c.label, labelCol - 14, LABEL_FONT);
              const ariaLabel = `${c.label}: ${series.map((s, j) => `${s.label} ${text(values[j] ?? null)}`).join(', ')}`;
              return (
                <g
                  key={c.key}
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
                  <text x={labelCol - 14} y={center} textAnchor="end" dominantBaseline="middle" className={cx(styles.label, styles.labelStrong)}>
                    {label}
                    {label !== c.label && <title>{c.label}</title>}
                  </text>
                  {series.map((s, j) => {
                    const v = values[j] ?? null;
                    const yBar = groupTop + j * (barSize + BAR_GAP);
                    const end = v === null ? plotX0 : scale.map(Math.min(Math.max(v, 0), top));
                    return (
                      <g key={s.key}>
                        {v !== null && v > 0 && <path d={barPath(plotX0, end, yBar, barSize)} fill={colors[j]} className={styles.bar} />}
                        {valueLabels && (
                          <text x={end + 6} y={yBar + barSize / 2} dominantBaseline="middle" className={cx(styles.value, styles.valueSmall, v === null && styles.valueFaint)}>
                            {text(v)}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </g>
              );
            })}
          </svg>
        );
      }}
    </ChartFrame>
  );
}
