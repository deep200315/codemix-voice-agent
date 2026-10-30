import styles from './Chart.module.css';

export interface TooltipRow {
  label: string;
  value: string;
  /** A short line key in the series color. */
  color?: string;
}

export interface TooltipData {
  /** Anchor, in the chart's px coordinates (1 SVG unit = 1 px). */
  x: number;
  y: number;
  title: string;
  rows: TooltipRow[];
  /** Muted footnote (a budget, a sample size). */
  note?: string;
}

const TOOLTIP_W = 240;
const OFFSET = 12;
/** Rows this close to the top get the readout under them instead of above. */
const TOP_ROOM = 120;

/** The hover / focus readout of a chart, positioned inside the frame just above its anchor (or
 * below it near the top) so the row being read stays visible, and flipped to the left when it
 * would run off the right edge. Hidden from assistive tech: the rows carry the same text in
 * their `aria-label` and in the chart's table twin. */
export function ChartTooltip({ data, width }: { data: TooltipData | null; width: number }) {
  if (!data) return null;
  const flip = data.x + OFFSET + TOOLTIP_W > width;
  const below = data.y < TOP_ROOM;
  const style = {
    ...(flip ? { right: Math.max(0, width - data.x + OFFSET) } : { left: data.x + OFFSET }),
    top: below ? data.y + 18 : data.y - 18,
    transform: below ? 'none' : 'translateY(-100%)',
  };
  return (
    <div className={styles.tooltip} style={style} aria-hidden="true">
      <div className={styles.tooltipTitle}>{data.title}</div>
      {data.rows.map((row, i) => (
        <div key={`${row.label}-${i}`} className={styles.tooltipRow}>
          <span className={styles.tooltipKey}>
            {row.color && <span className={styles.tooltipKeyLine} style={{ background: row.color }} />}
            <span className="truncate">{row.label}</span>
          </span>
          <span className={styles.tooltipValue}>{row.value}</span>
        </div>
      ))}
      {data.note && <div className={styles.tooltipNote}>{data.note}</div>}
    </div>
  );
}
