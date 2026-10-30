import { useState } from 'react';

import { BarChart, type BarDatum } from '@/components/charts';
import { Chip } from '@/components/Chip/Chip';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import { Tabs } from '@/components/Tabs/Tabs';
import type { ResultEntry, StageName } from '@/lib/api';
import { STAGES } from '@/lib/api';
import { STAGE_COLORS, STAGE_LABELS, TOTAL_BUDGET_MS } from '@/lib/colors';
import { formatMs, formatNumber } from '@/lib/format';

import { Block, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { type LatencyResult, type LatencyStage, type Parsed, parseLatency, shortModel, splitParsed } from '../results';
import { EvalSection } from '../Section';

function isStage(name: string): name is StageName {
  return (STAGES as readonly string[]).includes(name);
}

function stageLabel(name: string): string {
  return isStage(name) ? STAGE_LABELS[name] : name.toUpperCase();
}

function stageColor(name: string): string {
  return isStage(name) ? STAGE_COLORS[name] : 'var(--text-muted)';
}

function overBudget(stage: LatencyStage): boolean | null {
  if (!stage.warm || stage.budget_ms === null) return null;
  return stage.warm.p50_ms > stage.budget_ms;
}

function LatencyRun({ run }: { run: Parsed<LatencyResult> }) {
  const r = run.data;
  const total = r.total;
  const budget = total?.budget_ms ?? TOTAL_BUDGET_MS;
  const warmTotal = total?.warm?.p50_ms ?? null;
  const rows = [...r.stages, ...(total ? [total] : [])];

  const bars: BarDatum[] = r.stages
    .filter((s) => s.warm)
    .map((s) => ({
      key: s.stage,
      label: stageLabel(s.stage),
      value: s.warm?.p50_ms ?? null,
      color: stageColor(s.stage),
      marker: s.budget_ms ?? undefined,
      markerLabel: 'Budget',
      detail: [
        { label: 'Warm p95', value: formatMs(s.warm?.p95_ms) },
        { label: 'Cold p50', value: formatMs(s.cold?.p50_ms) },
        { label: 'Model', value: shortModel(s.model_version) },
      ],
    }));

  const columns: Column<LatencyStage>[] = [
    {
      key: 'stage',
      header: 'Stage',
      width: '140px',
      render: (s) => (
        <span className={styles.cellRow}>
          <span className={styles.dot} style={{ background: s.stage === 'total' ? 'var(--text)' : stageColor(s.stage) }} aria-hidden="true" />
          <span className={s.stage === 'total' ? undefined : 'mono'}>{s.stage === 'total' ? 'Total' : stageLabel(s.stage)}</span>
        </span>
      ),
    },
    { key: 'model', header: 'Model', width: '220px', muted: true, hideBelow: 'lg', render: (s) => (s.model_version ? <span className="mono" title={s.model_version}>{shortModel(s.model_version)}</span> : <span className="faint">—</span>) },
    { key: 'warm50', header: 'Warm p50', width: '100px', align: 'right', mono: true, render: (s) => formatMs(s.warm?.p50_ms), sortValue: (s) => s.warm?.p50_ms },
    { key: 'warm95', header: 'Warm p95', width: '100px', align: 'right', mono: true, hideBelow: 'md', render: (s) => formatMs(s.warm?.p95_ms), sortValue: (s) => s.warm?.p95_ms },
    { key: 'cold50', header: 'Cold p50', width: '100px', align: 'right', mono: true, hideBelow: 'md', render: (s) => formatMs(s.cold?.p50_ms), sortValue: (s) => s.cold?.p50_ms },
    { key: 'budget', header: 'Budget', width: '90px', align: 'right', mono: true, muted: true, render: (s) => formatMs(s.budget_ms), sortValue: (s) => s.budget_ms },
    {
      key: 'status',
      header: 'Status',
      width: '136px',
      render: (s) => {
        const over = overBudget(s);
        if (over === null) return <span className="faint">—</span>;
        return over ? (
          <Chip size="sm" tone="danger" dot>
            over budget
          </Chip>
        ) : (
          <Chip size="sm" tone="ok" dot>
            within budget
          </Chip>
        );
      },
    },
  ];

  return (
    <>
      <div className={styles.tiles}>
        <StatTile
          label="Warm total p50"
          value={formatMs(warmTotal)}
          unit={`/ ${formatMs(budget)} budget`}
          tone={warmTotal === null ? 'default' : warmTotal <= budget ? 'ok' : 'danger'}
          hint={warmTotal === null ? undefined : warmTotal <= budget ? 'Within the plan budget' : `${formatMs(warmTotal - budget)} over the plan budget`}
        />
        <StatTile label="Warm total p95" value={formatMs(total?.warm?.p95_ms)} hint="Tail of the warm runs" />
        <StatTile label="Cold total p50" value={formatMs(total?.cold?.p50_ms)} hint="First call: model loads and warm-up" />
        <StatTile
          label="Runs"
          value={r.n_runs === null ? '—' : formatNumber(r.n_runs, 0)}
          unit={r.n_utterances === null ? undefined : `over ${formatNumber(r.n_utterances, 0)} utterances`}
          hint={r.stages.filter((s) => overBudget(s) === true).length > 0 ? `${r.stages.filter((s) => overBudget(s) === true).map((s) => stageLabel(s.stage)).join(', ')} over budget` : 'Every stage within budget'}
        />
      </div>

      <Block title="Warm p50 per stage" hint="Tick = the stage's plan budget">
        <div className={styles.chart}>
          <BarChart
            title={`Warm median latency per stage for ${r.config_name}`}
            description="Horizontal bars of warm p50 per pipeline stage in stage colors, with a tick at each stage's budget."
            data={bars}
            valueLabel="Warm p50"
            valueFormat={(v) => formatMs(v)}
            rowHeight={48}
          />
        </div>
      </Block>
      <Block title="Cold and warm percentiles" hint="Cold = the first call in the process">
        <TableFrame>
          <Table columns={columns} rows={rows} rowKey={(s) => s.stage} caption={`Latency per stage for ${r.config_name}`} dense />
        </TableFrame>
      </Block>
    </>
  );
}

/** Latency: cold and warm percentiles per stage against the plan budget, per system. */
export function LatencySection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseLatency);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  // Default to the slowest real system, not a stub: that is the one worth reading first.
  const defaultRun = [...parsed].sort((a, b) => (b.data.total?.warm?.p50_ms ?? 0) - (a.data.total?.warm?.p50_ms ?? 0))[0];
  const selected = parsed.find((r) => r.entry.name === selectedName) ?? defaultRun;

  const subtitle = selected
    ? `${selected.data.config_name}: warm total p50 ${formatMs(selected.data.total?.warm?.p50_ms)} against the ${formatMs(selected.data.total?.budget_ms ?? TOTAL_BUDGET_MS)} budget; ${selected.data.stages.filter((s) => overBudget(s) === true).length} of ${selected.data.stages.length} stages over.`
    : 'Cold and warm p50 / p95 per pipeline stage against the plan budget.';

  return (
    <EvalSection
      id="latency"
      title="Latency"
      subtitle={subtitle}
      entries={entries}
      command="codemix eval-latency --config configs/<system>.yaml"
      description="Cold (first call) and warm percentiles per pipeline stage over repeated runs, next to the per-stage budget from the plan."
    >
      {parsed.length > 1 && selected && (
        <Tabs
          aria-label="System"
          variant="pill"
          size="sm"
          tabs={parsed.map((r) => ({ id: r.entry.name, label: r.data.config_name }))}
          value={selected.entry.name}
          onChange={setSelectedName}
        />
      )}
      {selected && <LatencyRun key={selected.entry.name} run={selected} />}
      <UnknownResults entries={unknown} reason="The file did not match the latency report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
