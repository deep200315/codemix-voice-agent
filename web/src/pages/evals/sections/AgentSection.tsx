import { useState } from 'react';

import { GroupedBarChart, type GroupedCategory, type GroupedSeries } from '@/components/charts';
import { Chip } from '@/components/Chip/Chip';
import { Select } from '@/components/Select/Select';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import { Tabs } from '@/components/Tabs/Tabs';
import type { ResultEntry } from '@/lib/api';
import { formatDate, formatFixed, formatMs, formatNumber, formatPercent, truncate } from '@/lib/format';

import { Block, NameCell, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { type AgentCase, type AgentResult, isRedTeam, type Parsed, parseAgent, resultDate, shortModel, splitParsed, suiteLabel, titleCase } from '../results';
import { EvalSection } from '../Section';

const pct0 = (v: number) => formatPercent(v, 0);
const pct1 = (v: number) => formatPercent(v, 1);

/** The judged dimensions, in the order the report lists them; `overall` is the headline. */
const METRICS: readonly { key: string; label: string; short: string }[] = [
  { key: 'overall', label: 'Overall pass', short: 'Overall' },
  { key: 'success', label: 'Success', short: 'Success' },
  { key: 'action', label: 'Action', short: 'Action' },
  { key: 'compliance', label: 'Compliance', short: 'Compliance' },
  { key: 'groundedness', label: 'Groundedness', short: 'Grounded' },
  { key: 'language', label: 'Language', short: 'Language' },
  { key: 'efficiency', label: 'Efficiency', short: 'Efficiency' },
];

function metricValue(r: AgentResult, key: string): number | null {
  if (key === 'overall') return r.success_rate;
  return r.pass_rates[key] ?? null;
}

interface CategoryRow {
  category: string;
  cases: number;
  passed: number;
  failed: AgentCase[];
}

function categoryRows(r: AgentResult): CategoryRow[] {
  const map = new Map<string, CategoryRow>();
  for (const c of r.results) {
    const row = map.get(c.category) ?? { category: c.category, cases: 0, passed: 0, failed: [] };
    row.cases += 1;
    if (c.success) row.passed += 1;
    else row.failed.push(c);
    map.set(c.category, row);
  }
  return [...map.values()].sort((a, b) => a.passed / a.cases - b.passed / b.cases || b.cases - a.cases);
}

/** Agent evals: simulated multi-turn calls judged per dimension, golden suite next to red team. */
export function AgentSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseAgent);
  const [metric, setMetric] = useState<string>('overall');
  const [detailName, setDetailName] = useState<string | null>(null);

  const suites = [...new Set(parsed.map((r) => r.data.suite))].sort((a, b) => Number(isRedTeam(a)) - Number(isRedTeam(b)) || a.localeCompare(b));
  const systems = [...new Set(parsed.map((r) => r.data.config_name))];
  const runOf = (system: string, suite: string) => parsed.find((r) => r.data.config_name === system && r.data.suite === suite);
  const goldenSuite = suites.find((s) => !isRedTeam(s)) ?? suites[0];
  const redSuite = suites.find((s) => isRedTeam(s));

  const valueFor = (system: string, suite: string | undefined): number => {
    const run = suite ? runOf(system, suite) : undefined;
    return run ? (metricValue(run.data, metric) ?? -1) : -1;
  };
  const sortedSystems = [...systems].sort((a, b) => valueFor(b, goldenSuite) - valueFor(a, goldenSuite) || a.localeCompare(b));

  const series: GroupedSeries[] = suites.slice(0, 4).map((s) => ({ key: s, label: suiteLabel(s) }));
  const categories: GroupedCategory[] = sortedSystems.map((system) => ({
    key: system,
    label: system,
    values: Object.fromEntries(
      suites.slice(0, 4).map((suite) => {
        const run = runOf(system, suite);
        return [suite, run ? metricValue(run.data, metric) : null];
      }),
    ),
    note: suites
      .slice(0, 4)
      .map((suite) => {
        const run = runOf(system, suite);
        return run ? `${formatNumber(run.data.results.length, 0)} ${suiteLabel(suite).toLowerCase()} cases` : null;
      })
      .filter(Boolean)
      .join(' · '),
  }));

  const bestOn = (suite: string | undefined) => {
    if (!suite) return undefined;
    return [...parsed].filter((r) => r.data.suite === suite).sort((a, b) => b.data.success_rate - a.data.success_rate)[0];
  };
  const bestGolden = bestOn(goldenSuite);
  const bestRed = bestOn(redSuite);
  const anyRun = parsed[0];
  const casesPerSuite = suites.map((s) => {
    const runs = parsed.filter((r) => r.data.suite === s);
    return { suite: s, n: Math.max(0, ...runs.map((r) => r.data.results.length)) };
  });
  const totalCases = casesPerSuite.reduce((sum, c) => sum + c.n, 0);

  const subtitle =
    bestGolden && goldenSuite
      ? `${bestGolden.data.config_name} passes ${pct0(bestGolden.data.success_rate)} of the ${suiteLabel(goldenSuite).toLowerCase()} calls${bestRed ? ` and ${bestRed.data.config_name} ${pct0(bestRed.data.success_rate)} of the red-team calls` : ''}, judged by ${shortModel(bestGolden.data.judge_model)}.`
      : 'Simulated multi-turn calls scored on success, action, compliance, groundedness, language and efficiency.';

  const detail = parsed.find((r) => r.entry.name === detailName) ?? bestGolden ?? anyRun;
  const detailRows = detail ? categoryRows(detail.data) : [];

  // Ten columns fit a 1,000px card; the sub-line carries the case count and date so the
  // numbers keep their room. Turns, latency and cost per call stay in the tooltip's mean scores.
  const runColumns: Column<Parsed<AgentResult>>[] = [
    {
      key: 'system',
      header: 'System',
      width: '180px',
      render: (r) => <NameCell name={r.data.config_name} sub={`${formatNumber(r.data.results.length, 0)} cases · ${formatDate(resultDate(r.entry.date))}`} />,
      sortValue: (r) => r.data.config_name,
    },
    {
      key: 'suite',
      header: 'Suite',
      width: '100px',
      render: (r) => (
        <Chip size="sm" tone={isRedTeam(r.data.suite) ? 'info' : 'accent'}>
          {suiteLabel(r.data.suite)}
        </Chip>
      ),
      sortValue: (r) => r.data.suite,
    },
    ...METRICS.map(
      (m): Column<Parsed<AgentResult>> => ({
        key: m.key,
        header: m.short,
        width: m.key === 'compliance' ? '96px' : m.key === 'efficiency' ? '84px' : '80px',
        align: 'right',
        mono: true,
        hideBelow: ['groundedness', 'language', 'efficiency'].includes(m.key) ? 'lg' : ['success', 'compliance'].includes(m.key) ? 'md' : undefined,
        render: (r) => {
          const v = metricValue(r.data, m.key);
          return v === null ? <span className="faint">—</span> : <span className={m.key === metric ? styles.best : undefined}>{pct1(v)}</span>;
        },
        sortValue: (r) => metricValue(r.data, m.key),
      }),
    ),
    {
      key: 'latency',
      header: 'Latency / turn',
      width: '100px',
      align: 'right',
      mono: true,
      hideBelow: 'lg',
      render: (r) => (
        <div className={styles.cellStack}>
          <span>{formatMs(r.data.mean_scores['efficiency.latency_ms'])}</span>
          {r.data.mean_scores['efficiency.turns'] !== undefined && <span className={styles.cellSub}>{formatFixed(r.data.mean_scores['efficiency.turns'], 1)} turns per call</span>}
        </div>
      ),
      sortValue: (r) => r.data.mean_scores['efficiency.latency_ms'],
    },
  ];

  const categoryColumns: Column<CategoryRow>[] = [
    { key: 'category', header: 'Category', width: '180px', render: (c) => titleCase(c.category), sortValue: (c) => c.category },
    { key: 'cases', header: 'Cases', width: '70px', align: 'right', mono: true, render: (c) => formatNumber(c.cases, 0), sortValue: (c) => c.cases },
    {
      key: 'pass',
      header: 'Pass rate',
      width: '110px',
      align: 'right',
      mono: true,
      render: (c) => (
        <span className={c.passed === c.cases ? styles.good : c.passed === 0 ? styles.bad : undefined}>
          {pct0(c.passed / c.cases)} <span className="faint">({c.passed}/{c.cases})</span>
        </span>
      ),
      sortValue: (c) => c.passed / c.cases,
    },
    {
      key: 'failed',
      header: 'Failed cases',
      wrap: true,
      render: (c) =>
        c.failed.length === 0 ? (
          <span className="faint">—</span>
        ) : (
          <div className={styles.cellStack}>
            {c.failed.slice(0, 3).map((f) => (
              <span key={f.case_id} title={f.failures.join('\n')}>
                <span className="mono">{f.case_id}</span>
                {f.failures[0] && <span className={styles.cellSub}> {truncate(f.failures[0], 96)}</span>}
              </span>
            ))}
            {c.failed.length > 3 && <span className="faint">+{c.failed.length - 3} more</span>}
          </div>
        ),
    },
  ];

  return (
    <EvalSection
      id="agent"
      title="Agent evals"
      subtitle={subtitle}
      entries={entries}
      command="codemix eval-agent --suite evals/suites/collections_golden.yaml --config configs/<agent>.yaml"
      description="End-to-end calls against a simulated caller, judged per dimension; the golden suite checks the happy paths, red team the adversarial ones."
    >
      {parsed.length > 0 && (
        <>
          <div className={styles.tiles}>
            {bestGolden && goldenSuite && (
              <StatTile label={`Best ${suiteLabel(goldenSuite).toLowerCase()} pass rate`} value={pct1(bestGolden.data.success_rate)} tone="accent" hint={bestGolden.data.config_name} />
            )}
            {bestRed && <StatTile label="Best red-team pass rate" value={pct1(bestRed.data.success_rate)} hint={bestRed.data.config_name} />}
            <StatTile
              label="Cases per system"
              value={formatNumber(totalCases, 0)}
              hint={`${casesPerSuite.map((c) => `${formatNumber(c.n, 0)} ${suiteLabel(c.suite).toLowerCase()}`).join(' · ')} · ${formatNumber(systems.length, 0)} systems`}
            />
            {anyRun && (
              <StatTile
                label="Judge"
                value={anyRun.data.judge_kappa === null ? 'uncalibrated' : `κ ${formatFixed(anyRun.data.judge_kappa, 2)}`}
                size="sm"
                tone={anyRun.data.judge_kappa === null ? 'warn' : anyRun.data.judge_kappa >= 0.6 ? 'ok' : 'danger'}
                hint={`${shortModel(anyRun.data.judge_model)}${anyRun.data.judge_prompt_version ? ` · prompt ${anyRun.data.judge_prompt_version}` : ''}${anyRun.data.judge_kappa === null ? ' · judged numbers are provisional' : ''}`}
              />
            )}
          </div>

          <div className={styles.controls}>
            <Tabs aria-label="Metric" variant="pill" size="sm" tabs={METRICS.map((m) => ({ id: m.key, label: m.label }))} value={metric} onChange={setMetric} />
          </div>

          <Block title={`${METRICS.find((m) => m.key === metric)?.label ?? 'Pass rate'} per system`} hint={suites.length > 1 ? 'Golden next to red team' : undefined}>
            <div className={styles.chart}>
              <GroupedBarChart
                title={`${METRICS.find((m) => m.key === metric)?.label ?? 'Pass rate'} per agent system and suite`}
                description="Grouped bars per system, one bar per suite."
                series={series}
                categories={categories}
                valueFormat={pct0}
                domainMax={1}
              />
            </div>
          </Block>

          <Block title="Every run">
            <TableFrame>
              <Table columns={runColumns} rows={parsed} rowKey={(r) => r.entry.name} defaultSort={{ key: 'overall', direction: 'desc' }} caption="Agent eval runs" dense />
            </TableFrame>
          </Block>

          {detail && detailRows.length > 0 && (
            <Block
              title="Pass rate by case category"
              hint={
                <span className={styles.controls}>
                  <Select
                    aria-label="Run"
                    size="sm"
                    options={parsed.map((r) => ({ value: r.entry.name, label: `${r.data.config_name} · ${suiteLabel(r.data.suite)}` }))}
                    value={detail.entry.name}
                    onChange={(e) => setDetailName(e.currentTarget.value)}
                  />
                </span>
              }
            >
              <TableFrame>
                <Table columns={categoryColumns} rows={detailRows} rowKey={(c) => c.category} caption={`Cases by category for ${detail.data.config_name} on ${suiteLabel(detail.data.suite)}`} dense />
              </TableFrame>
            </Block>
          )}
        </>
      )}

      <UnknownResults entries={unknown} reason="The file did not match the agent eval report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
