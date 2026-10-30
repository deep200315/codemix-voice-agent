import type { ReactNode } from 'react';

import { cx } from '@/lib/cx';

import styles from './Chart.module.css';
import { Legend, type LegendItem } from './Legend';
import { ChartTooltip, type TooltipData } from './Tooltip';
import { useMeasure } from './useMeasure';

export interface ChartFrameProps {
  /** Legend under the plot; pass it only for two or more series. */
  legend?: readonly LegendItem[];
  /** Muted line under the chart (sample size, what the axis means). */
  caption?: ReactNode;
  tooltip: TooltipData | null;
  /** A visually hidden table with the plotted numbers, so no value is hover-only. */
  table?: ReactNode;
  className?: string;
  /** Renders the SVG for the measured width. */
  children: (width: number) => ReactNode;
}

/** The container every chart sits in: it measures its width (the charts draw 1 unit = 1 px
 * so text never scales), hosts the tooltip layer and the table twin. */
export function ChartFrame({ legend, caption, tooltip, table, className, children }: ChartFrameProps) {
  const { ref, width, measured } = useMeasure<HTMLElement>();
  return (
    <figure ref={ref} className={cx(styles.frame, className)}>
      <div className={styles.plot} style={measured ? undefined : { visibility: 'hidden' }}>
        {children(width)}
      </div>
      {legend && legend.length > 1 && <Legend items={legend} />}
      {caption !== undefined && <figcaption className={styles.caption}>{caption}</figcaption>}
      <ChartTooltip data={tooltip} width={width} />
      {table}
    </figure>
  );
}
