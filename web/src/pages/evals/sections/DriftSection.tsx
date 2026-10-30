import { useState } from 'react';

import { BarChart, type BarDatum } from '@/components/charts';
import { Chip } from '@/components/Chip/Chip';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import { Tabs } from '@/components/Tabs/Tabs';
import type { ResultEntry } from '@/lib/api';
import { formatFixed, formatNumber } from '@/lib/format';

import { Block, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { baseName, type DriftResult, type DriftStat, type Parsed, parseDrift, splitParsed, titleCase } from '../results';
import { EvalSection } from '../Section';

/** The PSI alert level `codemix drift` uses when a window is clean (no alert carries it). */
const DEFAULT_PSI_THRESHOLD = 0.2;

interface DriftRow {
  stat: DriftStat;
  threshold: number | null;
  alerting: boolean;
  /** `value / threshold` for statistics whose threshold is on the value itself. */
  ratio: number | null;
}

function driftRows(r: DriftResult): DriftRow[] {
  return r.stats.map((stat) => {
    const alert = r.alerts.find((a) => a.feature === stat.feature && a.statistic === stat.statistic);
    const psi = stat.statistic.toLowerCase() === 'psi';
    const threshold = alert?.threshold ?? (psi ? DEFAULT_PSI_THRESHOLD : null);
    // MMD alerts on the p-value, so its "ratio" would mislead; PSI thresholds are on the value.
    const ratio = psi && threshold ? stat.value / threshold : null;
    return { stat, threshold, alerting: alert !== undefined, ratio };
  });
}

function statLabel(statistic: string): string {
  return statistic.toLowerCase() === 'mmd' ? 'MMD²' : statistic.toUpperCase();
}

/** `drift_mucs_traffic` -> `mucs_traffic`: the run name says more than the window file's stem. */
function windowLabel(run: Parsed<DriftResult>): string {
  return run.entry.name.replace(/^drift_/, '') || baseName(run.data.window);
}

function DriftRun({ run }: { run: Parsed<DriftResult> }) {
  const r = run.data;
  const rows = driftRows(r);
  const alerting = rows.filter((x) => x.alerting);
  const worst = [...rows].filter((x) => x.ratio !== null).sort((a, b) => (b.ratio ?? 0) - (a.ratio ?? 0))[0];
  const nReference = Math.max(0, ...r.stats.map((s) => s.n_reference ?? 0));

  const bars: BarDatum[] = rows
    .filter((x) => x.ratio !== null)
    .sort((a, b) => (b.ratio ?? 0) - (a.ratio ?? 0))
    .map((x) => ({
      key: `${x.stat.feature}-${x.stat.statistic}`,
      label: titleCase(x.stat.feature),
      value: x.ratio,
      tone: x.alerting ? 'danger' : 'ok',
      detail: [
        { label: statLabel(x.stat.statistic), value: formatFixed(x.stat.value, 3) },
        { label: 'Threshold', value: x.threshold === null ? '—' : formatFixed(x.threshold, 2) },
      ],
    }));

  const columns: Column<DriftRow>[] = [
    { key: 'feature', header: 'Feature', width: '170px', render: (x) => <span className="mono">{x.stat.feature}</span>, sortValue: (x) => x.stat.feature },
    { key: 'statistic', header: 'Statistic', width: '90px', muted: true, render: (x) => statLabel(x.stat.statistic), sortValue: (x) => x.stat.statistic },
    { key: 'value', header: 'Value', width: '90px', align: 'right', mono: true, render: (x) => formatFixed(x.stat.value, 4), sortValue: (x) => x.stat.value },
    { key: 'threshold', header: 'Threshold', width: '96px', align: 'right', mono: true, muted: true, hideBelow: 'md', render: (x) => (x.threshold === null ? '—' : formatFixed(x.threshold, 2)), sortValue: (x) => x.threshold },
    { key: 'p', header: 'p-value', width: '90px', align: 'right', mono: true, hideBelow: 'md', render: (x) => (x.stat.p_value === null ? <span className="faint">—</span> : formatFixed(x.stat.p_value, 4)), sortValue: (x) => x.stat.p_value },
    { key: 'nref', header: 'n ref', width: '80px', align: 'right', mono: true, hideBelow: 'lg', render: (x) => (x.stat.n_reference === null ? '—' : formatNumber(x.stat.n_reference, 0)), sortValue: (x) => x.stat.n_reference },
    { key: 'nwin', header: 'n window', width: '90px', align: 'right', mono: true, hideBelow: 'lg', render: (x) => (x.stat.n_window === null ? '—' : formatNumber(x.stat.n_window, 0)), sortValue: (x) => x.stat.n_window },
    {
      key: 'status',
      header: 'Status',
      width: '96px',
      render: (x) =>
        x.alerting ? (
          <Chip size="sm" tone="danger" dot>
            alert
          </Chip>
        ) : (
          <Chip size="sm" tone="ok" dot>
            ok
          </Chip>
        ),
      sortValue: (x) => (x.alerting ? 1 : 0),
    },
  ];

  return (
    <>
      <div className={styles.tiles}>
        <StatTile label="Status" value={r.alerting ? 'Alerting' : 'Clear'} tone={r.alerting ? 'danger' : 'ok'} size="sm" hint={r.alerting ? 'At least one feature drifted past its threshold' : 'Every feature within its threshold'} />
        <StatTile label="Features alerting" value={formatNumber(alerting.length, 0)} unit={`/ ${formatNumber(rows.length, 0)}`} tone={alerting.length > 0 ? 'danger' : 'default'} hint={alerting.length > 0 ? alerting.map((x) => x.stat.feature).join(', ') : undefined} />
        <StatTile label="Window" value={r.n_turns === null ? '—' : formatNumber(r.n_turns, 0)} unit="turns" hint={baseName(r.window)} />
        <StatTile label="Reference" value={nReference > 0 ? formatNumber(nReference, 0) : '—'} unit="turns" hint={baseName(r.reference)} />
        {worst && worst.ratio !== null && <StatTile label="Largest PSI" value={formatFixed(worst.stat.value, 2)} hint={`${worst.stat.feature} · ${formatFixed(worst.ratio, 1)}× the threshold`} />}
      </div>

      {bars.length > 0 && (
        <Block title="PSI against its threshold" hint="1× = the alert threshold">
          <div className={styles.chart}>
            <BarChart
              title={`Population stability index as a multiple of the threshold, ${baseName(r.window)}`}
              description="Horizontal bars of PSI divided by its alert threshold per feature; red bars alert."
              data={bars}
              valueLabel="× threshold"
              valueFormat={(v) => `${formatFixed(v, 1)}×`}
              references={[{ value: 1, label: 'threshold' }]}
            />
          </div>
        </Block>
      )}
      <Block title="Every statistic" hint="MMD² alerts on its p-value">
        <TableFrame>
          <Table columns={columns} rows={rows} rowKey={(x) => `${x.stat.feature}-${x.stat.statistic}`} caption={`Drift statistics for ${baseName(r.window)}`} dense />
        </TableFrame>
      </Block>
    </>
  );
}

/** Drift: PSI and MMD of a traffic window against the training reference. */
export function DriftSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseDrift);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  // The alerting window first: that is the one someone opened this page for.
  const defaultRun = [...parsed].sort((a, b) => Number(b.data.alerting) - Number(a.data.alerting))[0];
  const selected = parsed.find((r) => r.entry.name === selectedName) ?? defaultRun;

  const alertingWindows = parsed.filter((r) => r.data.alerting);
  const subtitle =
    parsed.length > 0
      ? alertingWindows.length > 0
        ? `${alertingWindows.map(windowLabel).join(', ')} ${alertingWindows.length === 1 ? 'drifts' : 'drift'} from the reference; ${parsed.length - alertingWindows.length} of ${parsed.length} windows are clear.`
        : `All ${parsed.length} ${parsed.length === 1 ? 'window is' : 'windows are'} within their thresholds.`
      : 'Population stability of the live traffic against the synthetic training distribution.';

  return (
    <EvalSection
      id="drift"
      title="Drift"
      subtitle={subtitle}
      entries={entries}
      command="codemix drift --window data/traffic/server/turns.jsonl"
      description="PSI per feature and an embedding MMD test of a traffic window against the training reference, with the alerts they raise."
    >
      {parsed.length > 1 && selected && (
        <Tabs
          aria-label="Window"
          variant="pill"
          size="sm"
          tabs={parsed.map((r) => ({ id: r.entry.name, label: windowLabel(r) }))}
          value={selected.entry.name}
          onChange={setSelectedName}
        />
      )}
      {selected && <DriftRun key={selected.entry.name} run={selected} />}
      <UnknownResults entries={unknown} reason="The file did not match the drift report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
