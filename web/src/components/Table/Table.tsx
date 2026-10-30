import { ArrowDown, ArrowUp } from 'lucide-react';
import { type KeyboardEvent, type MouseEvent, type ReactNode, useMemo, useState } from 'react';

import { cx } from '@/lib/cx';

import { Skeleton } from '../Skeleton/Skeleton';
import styles from './Table.module.css';

export interface Column<T> {
  /** Unique key; also the default `aria-sort` identity. */
  key: string;
  header: ReactNode;
  /** Cell content for a row. */
  render: (row: T, index: number) => ReactNode;
  /** CSS width (`120px`, `30%`); unset columns share the rest. */
  width?: string;
  align?: 'left' | 'right' | 'center';
  /** Monospace cells (ids, ms, scores). */
  mono?: boolean;
  /** Secondary color. */
  muted?: boolean;
  /** Enables sorting by this value (client side). */
  sortValue?: (row: T) => string | number | null | undefined;
  /** Hide under this width (`'md'` hides below 720px, `'lg'` below 1000px). */
  hideBelow?: 'md' | 'lg';
  /** Cells wrap instead of truncating. */
  wrap?: boolean;
}

export interface SortState {
  key: string;
  direction: 'asc' | 'desc';
}

export interface TableProps<T> {
  columns: Column<T>[];
  rows: readonly T[];
  rowKey: (row: T, index: number) => string;
  /** Makes rows clickable (hover, pointer, Enter / Space). */
  onRowClick?: (row: T, event: MouseEvent | KeyboardEvent) => void;
  /** Highlighted row. */
  selectedKey?: string | null;
  /** Shown in place of the body when `rows` is empty. */
  emptyState?: ReactNode;
  /** Skeleton rows while loading. */
  loading?: boolean;
  loadingRows?: number;
  /** Sticky header while the table scrolls (default on). Give the wrapper a `maxHeight` to
   * scroll inside the card, or leave it to the page. */
  stickyHeader?: boolean;
  maxHeight?: number | string;
  /** Initial sort; sorting is controlled internally unless `sort` / `onSortChange` are given. */
  defaultSort?: SortState;
  sort?: SortState;
  onSortChange?: (sort: SortState) => void;
  /** Row density. */
  dense?: boolean;
  caption?: string;
  className?: string;
}

function compare(a: string | number | null | undefined, b: string | number | null | undefined): number {
  if (a === b) return 0;
  if (a === null || a === undefined) return 1;
  if (b === null || b === undefined) return -1;
  if (typeof a === 'number' && typeof b === 'number') return a - b;
  return String(a).localeCompare(String(b), 'en', { numeric: true, sensitivity: 'base' });
}

/** A typed data table with sticky header, optional sorting and an empty state. */
export function Table<T>({
  columns,
  rows,
  rowKey,
  onRowClick,
  selectedKey,
  emptyState,
  loading = false,
  loadingRows = 5,
  stickyHeader = true,
  maxHeight,
  defaultSort,
  sort: controlledSort,
  onSortChange,
  dense = false,
  caption,
  className,
}: TableProps<T>) {
  const [innerSort, setInnerSort] = useState<SortState | undefined>(defaultSort);
  const sort = controlledSort ?? innerSort;

  const sorted = useMemo(() => {
    if (!sort) return rows;
    const col = columns.find((c) => c.key === sort.key);
    if (!col?.sortValue) return rows;
    const sortValue = col.sortValue;
    const dir = sort.direction === 'asc' ? 1 : -1;
    return rows
      .map((row, i) => ({ row, i }))
      .sort((a, b) => compare(sortValue(a.row), sortValue(b.row)) * dir || a.i - b.i)
      .map((x) => x.row);
  }, [rows, sort, columns]);

  const toggleSort = (col: Column<T>) => {
    if (!col.sortValue) return;
    const next: SortState =
      sort?.key === col.key ? { key: col.key, direction: sort.direction === 'asc' ? 'desc' : 'asc' } : { key: col.key, direction: 'desc' };
    setInnerSort(next);
    onSortChange?.(next);
  };

  const interactive = !!onRowClick;

  return (
    <div className={cx(styles.wrap, className)} style={maxHeight !== undefined ? { maxHeight, overflow: 'auto' } : undefined}>
      <table className={cx(styles.table, dense && styles.dense, stickyHeader && styles.sticky)}>
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead>
          <tr>
            {columns.map((c) => {
              const active = sort?.key === c.key;
              const ariaSort = active ? (sort.direction === 'asc' ? 'ascending' : 'descending') : undefined;
              return (
                <th
                  key={c.key}
                  scope="col"
                  style={c.width ? { width: c.width } : undefined}
                  aria-sort={c.sortValue ? ariaSort ?? 'none' : undefined}
                  className={cx(styles.th, c.align && styles[`align-${c.align}`], c.hideBelow && styles[`hide-${c.hideBelow}`])}
                >
                  {c.sortValue ? (
                    <button type="button" className={cx(styles.sortButton, active && styles.sortActive)} onClick={() => toggleSort(c)}>
                      <span>{c.header}</span>
                      <span className={styles.sortIcon} aria-hidden="true">
                        {active && sort.direction === 'asc' ? <ArrowUp size={12} /> : <ArrowDown size={12} />}
                      </span>
                    </button>
                  ) : (
                    c.header
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {loading
            ? Array.from({ length: loadingRows }, (_, i) => (
                <tr key={`skeleton-${i}`} className={styles.tr}>
                  {columns.map((c) => (
                    <td key={c.key} className={cx(styles.td, c.hideBelow && styles[`hide-${c.hideBelow}`])}>
                      <Skeleton width={i % 2 ? '70%' : '90%'} />
                    </td>
                  ))}
                </tr>
              ))
            : sorted.map((row, i) => {
                const key = rowKey(row, i);
                const selected = selectedKey !== undefined && selectedKey !== null && selectedKey === key;
                return (
                  <tr
                    key={key}
                    className={cx(styles.tr, interactive && styles.clickable, selected && styles.selected)}
                    onClick={interactive ? (e) => onRowClick(row, e) : undefined}
                    onKeyDown={
                      interactive
                        ? (e) => {
                            if (e.target !== e.currentTarget) return;
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              onRowClick(row, e);
                            }
                          }
                        : undefined
                    }
                    tabIndex={interactive ? 0 : undefined}
                    aria-selected={selected || undefined}
                  >
                    {columns.map((c) => (
                      <td
                        key={c.key}
                        className={cx(
                          styles.td,
                          c.align && styles[`align-${c.align}`],
                          c.mono && styles.mono,
                          c.muted && styles.muted,
                          c.wrap && styles.wrap,
                          c.hideBelow && styles[`hide-${c.hideBelow}`],
                        )}
                      >
                        {c.render(row, i)}
                      </td>
                    ))}
                  </tr>
                );
              })}
        </tbody>
      </table>
      {!loading && rows.length === 0 && <div className={styles.empty}>{emptyState ?? <p className={styles.emptyText}>Nothing here yet.</p>}</div>}
    </div>
  );
}
