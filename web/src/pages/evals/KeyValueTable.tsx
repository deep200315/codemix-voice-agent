import { Chip } from '@/components/Chip/Chip';
import type { JsonValue, ResultEntry } from '@/lib/api';
import { cx } from '@/lib/cx';
import { formatDate } from '@/lib/format';

import styles from './EvalsPage.module.css';
import { flattenJson, resultDate } from './results';

const MAX_ROWS = 80;

export interface KeyValueTableProps {
  data: JsonValue;
  /** Caption for assistive tech. */
  title: string;
}

/** The fallback view of a result whose shape the page does not know: its JSON flattened to
 * dotted keys, with the raw document behind a disclosure. */
export function KeyValueTable({ data, title }: KeyValueTableProps) {
  const rows = flattenJson(data);
  const shown = rows.slice(0, MAX_ROWS);
  return (
    <div className={styles.kv}>
      <div className={styles.tableFrame}>
        <table className={styles.kvTable}>
          <caption className="sr-only">{title}</caption>
          <tbody>
            {shown.map((row) => (
              <tr key={row.key}>
                <th scope="row" className={styles.kvKey}>
                  {row.key}
                </th>
                <td className={cx(styles.kvValue, row.mono && 'mono')}>{row.value}</td>
              </tr>
            ))}
            {shown.length === 0 && (
              <tr>
                <td className={styles.kvValue} colSpan={2}>
                  <span className="muted">Empty document.</span>
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {rows.length > MAX_ROWS && <p className={styles.note}>Showing the first {MAX_ROWS} of {rows.length} fields; the raw JSON has everything.</p>}
      <details className={styles.raw}>
        <summary>Raw JSON</summary>
        <pre className={cx(styles.rawPre, 'mono')}>{JSON.stringify(data, null, 2)}</pre>
      </details>
    </div>
  );
}

export interface UnknownResultsProps {
  entries: readonly ResultEntry[];
  /** Why they are here ("the file did not match the ASR report shape"). */
  reason: string;
}

/** Result files a section could not interpret, each as a key/value table with its provenance. */
export function UnknownResults({ entries, reason }: UnknownResultsProps) {
  if (entries.length === 0) return null;
  return (
    <>
      {entries.map((entry) => (
        <div key={entry.name} className={styles.unknown}>
          <div className={styles.unknownHead}>
            <span className="mono">{entry.name}</span>
            <Chip size="sm">{entry.kind}</Chip>
            <Chip size="sm" mono>
              {formatDate(resultDate(entry.date))}
            </Chip>
            <span className={styles.note}>{reason}</span>
          </div>
          <KeyValueTable data={entry.data} title={entry.name} />
        </div>
      ))}
    </>
  );
}
