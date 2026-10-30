import { useState } from 'react';

import { GroupedBarChart, type GroupedCategory, StackedBar, type StackRow, type StackSeries } from '@/components/charts';
import { Chip } from '@/components/Chip/Chip';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import { Tabs } from '@/components/Tabs/Tabs';
import type { ResultEntry } from '@/lib/api';
import { ROUTE_COLORS, ROUTE_LABELS } from '@/lib/colors';
import { formatFixed, formatNumber, formatPercent } from '@/lib/format';

import { Block, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { baseName, type Parsed, parseRouting, type RoutingPolicy, type RoutingResult, splitParsed, titleCase } from '../results';
import { EvalSection } from '../Section';

const pct0 = (v: number) => formatPercent(v, 0);
const pct1 = (v: number) => formatPercent(v, 1);

const ROUTE_SERIES: StackSeries[] = [
  { key: 'small', label: ROUTE_LABELS.small, color: ROUTE_COLORS.small },
  { key: 'large', label: ROUTE_LABELS.large, color: ROUTE_COLORS.large },
  { key: 'human', label: ROUTE_LABELS.human, color: ROUTE_COLORS.human },
  { key: 'clarify', label: ROUTE_LABELS.clarify, color: ROUTE_COLORS.clarify },
];

function routeRow(p: RoutingPolicy): StackRow {
  return {
    key: p.policy,
    label: titleCase(p.policy),
    values: { small: Math.max(0, p.n_llm_turns - p.n_large), large: p.n_large, human: p.n_human, clarify: p.n_clarify },
    note: `${formatNumber(p.n_turns, 0)} turns`,
  };
}

function RoutingRun({ run }: { run: Parsed<RoutingResult> }) {
  const r = run.data;
  const policies = r.policies;
  const onTarget = policies.filter((p) => p.meets_target);
  const bestQuality = [...policies].sort((a, b) => b.quality - a.quality)[0];
  const cheapestOnTarget = [...onTarget].sort((a, b) => a.relative_cost - b.relative_cost)[0];
  const learned = policies.find((p) => p.policy === 'learned');
  const frontier = policies.filter((p) => p.on_frontier).map((p) => titleCase(p.policy));

  const categories: GroupedCategory[] = policies.map((p) => ({
    key: p.policy,
    label: titleCase(p.policy),
    values: { quality: p.quality_vs_large, cost: p.relative_cost },
    note: `${pct0(p.large_ratio ?? 0)} large calls · ${p.meets_target ? 'meets target' : 'misses target'}`,
  }));

  const columns: Column<RoutingPolicy>[] = [
    { key: 'policy', header: 'Router', width: '150px', render: (p) => <span className="mono">{p.policy}</span>, sortValue: (p) => p.policy },
    { key: 'quality', header: 'Quality', width: '84px', align: 'right', mono: true, render: (p) => formatFixed(p.quality, 3), sortValue: (p) => p.quality },
    {
      key: 'vs',
      header: 'vs always-large',
      width: '128px',
      align: 'right',
      mono: true,
      render: (p) => <span className={bestQuality && p.policy === bestQuality.policy ? styles.best : undefined}>{p.quality_vs_large === null ? '—' : pct1(p.quality_vs_large)}</span>,
      sortValue: (p) => p.quality_vs_large,
    },
    { key: 'large', header: 'Large calls', width: '100px', align: 'right', mono: true, render: (p) => (p.large_ratio === null ? '—' : pct1(p.large_ratio)), sortValue: (p) => p.large_ratio },
    { key: 'cost', header: 'Relative cost', width: '110px', align: 'right', mono: true, render: (p) => `${formatFixed(p.relative_cost, 2)}×`, sortValue: (p) => p.relative_cost },
    { key: 'human', header: 'Human', width: '76px', align: 'right', mono: true, hideBelow: 'lg', render: (p) => formatNumber(p.n_human, 0), sortValue: (p) => p.n_human },
    { key: 'clarify', header: 'Clarify', width: '76px', align: 'right', mono: true, hideBelow: 'lg', render: (p) => formatNumber(p.n_clarify, 0), sortValue: (p) => p.n_clarify },
    {
      key: 'frontier',
      header: 'Frontier',
      width: '96px',
      hideBelow: 'lg',
      render: (p) => (p.on_frontier ? <Chip size="sm" tone="info">on frontier</Chip> : <span className="faint">—</span>),
      sortValue: (p) => (p.on_frontier ? 1 : 0),
    },
    {
      key: 'target',
      header: 'Target',
      width: '96px',
      render: (p) => (p.meets_target ? <Chip size="sm" tone="ok" dot>met</Chip> : <Chip size="sm" tone="neutral">missed</Chip>),
      sortValue: (p) => (p.meets_target ? 1 : 0),
    },
  ];

  return (
    <>
      <div className={styles.tiles}>
        <StatTile
          label="Routers meeting the target"
          value={formatNumber(onTarget.length, 0)}
          unit={`/ ${formatNumber(policies.length, 0)}`}
          tone={onTarget.length > 0 ? 'ok' : 'danger'}
          hint={
            r.target_quality !== null && r.target_large_ratio !== null
              ? `≥ ${pct0(r.target_quality)} of always-large quality at ≤ ${pct0(r.target_large_ratio)} large calls`
              : undefined
          }
        />
        {bestQuality && (
          <StatTile
            label="Best quality"
            value={bestQuality.quality_vs_large === null ? formatFixed(bestQuality.quality, 2) : pct1(bestQuality.quality_vs_large)}
            tone="accent"
            unit={bestQuality.quality_vs_large === null ? undefined : 'of always-large'}
            hint={`${bestQuality.policy} · ${formatFixed(bestQuality.relative_cost, 2)}× cost`}
          />
        )}
        {cheapestOnTarget && cheapestOnTarget.policy !== bestQuality?.policy && (
          <StatTile label="Cheapest on target" value={`${formatFixed(cheapestOnTarget.relative_cost, 2)}×`} hint={`${cheapestOnTarget.policy} · ${pct0(cheapestOnTarget.large_ratio ?? 0)} large calls`} />
        )}
        {learned && (
          <StatTile
            label="Learned router"
            value={learned.quality_vs_large === null ? formatFixed(learned.quality, 2) : pct1(learned.quality_vs_large)}
            unit="of always-large"
            hint={`${pct0(learned.large_ratio ?? 0)} large calls · ${formatFixed(learned.relative_cost, 2)}× cost${learned.meets_target ? ' · on target' : ''}`}
          />
        )}
        <StatTile
          label="Holdout"
          value={r.n_rows === null ? '—' : formatNumber(r.n_rows, 0)}
          unit="turns"
          hint={[r.split, r.large_cost === null ? null : `large call costs ${formatFixed(r.large_cost, 0)}×`].filter(Boolean).join(' · ') || undefined}
        />
      </div>

      <div className={styles.split}>
        <Block title="Quality and cost, indexed to always-large" hint="1.0 = the always-large router">
          <div className={styles.chart}>
            <GroupedBarChart
              title="Quality and relative cost per router, indexed to always-large"
              description="Grouped bars per router: quality as a share of the always-large router's quality, and relative cost."
              series={[
                { key: 'quality', label: 'Quality vs always-large' },
                { key: 'cost', label: 'Relative cost' },
              ]}
              categories={categories}
              valueFormat={pct0}
              references={[{ value: 1, label: 'always-large' }]}
            />
          </div>
        </Block>
        <Block title="Where each router sends the turns" hint={frontier.length > 0 ? `Frontier: ${frontier.join(', ')}` : undefined}>
          <div className={styles.chart}>
            <StackedBar title="Route mix per router" series={ROUTE_SERIES} rows={policies.map(routeRow)} showLabels />
          </div>
        </Block>
      </div>

      <Block title="Quality vs cost" hint={r.labels ? `Labels ${baseName(r.labels)}${r.delta === null ? '' : ` · large wins by > ${formatFixed(r.delta, 1)}`}` : undefined}>
        <TableFrame>
          <Table columns={columns} rows={policies} rowKey={(p) => p.policy} defaultSort={{ key: 'vs', direction: 'desc' }} caption="Routing policies" dense />
        </TableFrame>
      </Block>
    </>
  );
}

/** Routing: quality against cost for every router policy on the labelled holdout. */
export function RoutingSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseRouting);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const selected = parsed.find((r) => r.entry.name === selectedName) ?? parsed[0];

  const onTarget = selected?.data.policies.filter((p) => p.meets_target) ?? [];
  const bestOnTarget = [...onTarget].sort((a, b) => (b.quality_vs_large ?? 0) - (a.quality_vs_large ?? 0))[0];
  const subtitle = selected
    ? bestOnTarget && bestOnTarget.quality_vs_large !== null
      ? `${titleCase(bestOnTarget.policy)} keeps ${pct0(bestOnTarget.quality_vs_large)} of always-large quality at ${pct0(bestOnTarget.relative_cost)} of the cost; ${formatNumber(onTarget.length, 0)} of ${formatNumber(selected.data.policies.length, 0)} routers meet the target.`
      : `No router meets the target yet on ${formatNumber(selected.data.n_rows ?? 0, 0)} holdout turns.`
    : 'Judge quality against relative cost for each router policy, with the always-large baseline at 1.0.';

  return (
    <EvalSection
      id="routing"
      title="Routing"
      subtitle={subtitle}
      entries={entries}
      command="codemix eval-routing"
      description="Mean judge quality, large-model share and relative cost per router policy on the labelled holdout, against the always-large baseline."
    >
      {parsed.length > 1 && selected && (
        <Tabs
          aria-label="Routing run"
          variant="pill"
          size="sm"
          tabs={parsed.map((r) => ({ id: r.entry.name, label: baseName(r.data.labels) === '—' ? r.entry.name : baseName(r.data.labels) }))}
          value={selected.entry.name}
          onChange={setSelectedName}
        />
      )}
      {selected && <RoutingRun key={selected.entry.name} run={selected} />}
      <UnknownResults entries={unknown} reason="The file did not match the routing report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
