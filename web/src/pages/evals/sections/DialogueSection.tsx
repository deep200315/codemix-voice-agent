import { useState } from 'react';

import { BarChart, type BarDatum } from '@/components/charts';
import { Select } from '@/components/Select/Select';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import { Tabs } from '@/components/Tabs/Tabs';
import type { ResultEntry } from '@/lib/api';
import { LANG_LABELS } from '@/lib/colors';
import { formatDate, formatFixed, formatMs, formatNumber, formatPercent } from '@/lib/format';

import { Block, NameCell, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { type DialogueResult, type DialogueSlice, type Parsed, parseDialogue, resultDate, shortModel, splitParsed, titleCase } from '../results';
import { EvalSection } from '../Section';

const pct0 = (v: number) => formatPercent(v, 0);
const pct1 = (v: number) => formatPercent(v, 1);

interface Metric {
  key: string;
  label: string;
  /** Column header, short enough for a 96px column. */
  short: string;
  get: (s: DialogueSlice) => number | null;
  format: (v: number) => string;
  tickFormat: (v: number) => string;
  higherIsBetter: boolean;
  /** A share in [0, 1]: the axis ends at 100%. */
  ratio: boolean;
}

const METRICS: readonly Metric[] = [
  { key: 'schema', label: 'Schema validity', short: 'Schema', get: (s) => s.schema_validity, format: pct1, tickFormat: pct0, higherIsBetter: true, ratio: true },
  { key: 'lang', label: 'Language match', short: 'Lang match', get: (s) => s.language_match, format: pct1, tickFormat: pct0, higherIsBetter: true, ratio: true },
  { key: 'action', label: 'Action accuracy', short: 'Action', get: (s) => s.action?.accuracy ?? null, format: pct1, tickFormat: pct0, higherIsBetter: true, ratio: true },
  { key: 'emotion', label: 'Emotion accuracy', short: 'Emotion', get: (s) => s.emotion?.accuracy ?? null, format: pct1, tickFormat: pct0, higherIsBetter: true, ratio: true },
  { key: 'english', label: 'English to mixed', short: 'EN → mixed', get: (s) => s.pure_english_to_mixed, format: pct1, tickFormat: pct0, higherIsBetter: false, ratio: true },
  { key: 'violations', label: 'Policy violations', short: 'Violations', get: (s) => s.policy_violation_rate, format: pct1, tickFormat: pct0, higherIsBetter: false, ratio: true },
  { key: 'citations', label: 'Citation recall', short: 'Cite recall', get: (s) => s.citations?.recall_in_context ?? null, format: pct1, tickFormat: pct0, higherIsBetter: true, ratio: true },
  { key: 'latency', label: 'LLM p50', short: 'LLM p50 / p95', get: (s) => s.llm_latency?.p50_ms ?? null, format: (v) => formatMs(v), tickFormat: (v) => formatMs(v), higherIsBetter: false, ratio: false },
];

type SliceKey = 'overall' | `lang:${string}` | `situation:${string}`;

function sliceOf(run: DialogueResult, key: SliceKey): DialogueSlice | null {
  if (key === 'overall') return run.overall;
  if (key.startsWith('lang:')) return run.by_lang[key.slice(5)] ?? null;
  return run.by_situation[key.slice(10)] ?? null;
}

function sliceLabel(key: SliceKey): string {
  if (key === 'overall') return 'All rows';
  if (key.startsWith('lang:')) {
    const lang = key.slice(5);
    return LANG_LABELS[lang as keyof typeof LANG_LABELS] ?? lang;
  }
  return titleCase(key.slice(10));
}

/** The off-the-shelf model: no adapter, not a fused checkpoint under `models/`. Falls back to the
 * earliest run so the deltas always have something to compare against. */
function baselineOf(runs: readonly Parsed<DialogueResult>[]): Parsed<DialogueResult> | undefined {
  return (
    runs.find((r) => r.data.adapter === null && !r.data.model.startsWith('models/')) ??
    [...runs].sort((a, b) => (a.data.created_at ?? '').localeCompare(b.data.created_at ?? ''))[0]
  );
}

function bestOn(runs: readonly Parsed<DialogueResult>[], metric: Metric, slice: SliceKey): { run: Parsed<DialogueResult>; value: number } | null {
  let best: { run: Parsed<DialogueResult>; value: number } | null = null;
  for (const run of runs) {
    const s = sliceOf(run.data, slice);
    const value = s ? metric.get(s) : null;
    if (value === null) continue;
    if (!best || (metric.higherIsBetter ? value > best.value : value < best.value)) best = { run, value };
  }
  return best;
}

/** Dialogue LLM: schema, label accuracy, language match and safety per config on the synthetic test set. */
export function DialogueSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseDialogue);
  const [metricKey, setMetricKey] = useState<string>(METRICS[0]?.key ?? 'schema');
  const [slice, setSlice] = useState<SliceKey>('overall');
  const metric = METRICS.find((m) => m.key === metricKey) ?? METRICS[0];
  const baseline = baselineOf(parsed);

  const langKeys = [...new Set(parsed.flatMap((r) => Object.keys(r.data.by_lang)))];
  const situationKeys = [...new Set(parsed.flatMap((r) => Object.keys(r.data.by_situation)))].sort();
  const sliceOptions = [
    { value: 'overall', label: 'All rows' },
    ...langKeys.map((l) => ({ value: `lang:${l}`, label: sliceLabel(`lang:${l}`) })),
    ...situationKeys.map((s) => ({ value: `situation:${s}`, label: sliceLabel(`situation:${s}`) })),
  ];

  const schemaMetric = METRICS[0];
  const schemaBest = schemaMetric ? bestOn(parsed, schemaMetric, slice) : null;
  const schemaBase = baseline ? (sliceOf(baseline.data, slice)?.schema_validity ?? null) : null;
  const subtitle =
    schemaBest && baseline && schemaBase !== null && schemaBest.run.entry.name !== baseline.entry.name
      ? `Schema validity ${pct0(schemaBase)} → ${pct1(schemaBest.value)} from ${baseline.data.config_name} to ${schemaBest.run.data.config_name} on ${formatNumber(schemaBest.run.data.overall.n_rows, 0)} held-out rows.`
      : 'Reply schema, emotion and action accuracy, language match and policy safety per dialogue config.';

  const ranked = metric
    ? [...parsed]
        .map((run) => {
          const s = sliceOf(run.data, slice);
          return { run, value: s ? metric.get(s) : null };
        })
        .sort((a, b) => {
          if (a.value === null) return 1;
          if (b.value === null) return -1;
          return metric.higherIsBetter ? b.value - a.value : a.value - b.value;
        })
    : [];
  const bestKey = ranked[0]?.value === null ? null : (ranked[0]?.run.entry.name ?? null);
  const bars: BarDatum[] = ranked.map(({ run, value }) => {
    const s = sliceOf(run.data, slice);
    return {
      key: run.entry.name,
      label: run.data.config_name,
      value,
      detail: s
        ? [
            { label: 'Rows', value: formatNumber(s.n_rows, 0) },
            { label: 'Language match', value: s.language_match === null ? '—' : pct1(s.language_match) },
            { label: 'Action accuracy', value: s.action ? pct1(s.action.accuracy) : '—' },
          ]
        : undefined,
    };
  });

  const tileMetrics = METRICS.filter((m) => ['schema', 'lang', 'action', 'english', 'violations'].includes(m.key));

  const columns: Column<Parsed<DialogueResult>>[] = [
    {
      key: 'system',
      header: 'Config',
      width: '200px',
      render: (r) => <NameCell name={r.data.config_name} sub={r.data.adapter ? `${shortModel(r.data.model)} + ${shortModel(r.data.adapter)}` : shortModel(r.data.model)} />,
      sortValue: (r) => r.data.config_name,
    },
    { key: 'rows', header: 'Rows', width: '70px', align: 'right', mono: true, hideBelow: 'lg', render: (r) => formatNumber(sliceOf(r.data, slice)?.n_rows ?? 0, 0), sortValue: (r) => sliceOf(r.data, slice)?.n_rows },
    ...METRICS.map(
      (m): Column<Parsed<DialogueResult>> => ({
        key: m.key,
        header: m.short,
        width: m.key === 'latency' ? '130px' : '96px',
        align: 'right',
        mono: true,
        hideBelow: ['emotion', 'citations', 'violations'].includes(m.key) ? 'lg' : ['english', 'latency'].includes(m.key) ? 'md' : undefined,
        render: (r) => {
          const s = sliceOf(r.data, slice);
          const v = s ? m.get(s) : null;
          if (v === null) return <span className="faint">—</span>;
          if (m.key === 'latency' && s?.llm_latency) return `${formatMs(s.llm_latency.p50_ms)} / ${formatMs(s.llm_latency.p95_ms)}`;
          return <span className={metric && m.key === metric.key && r.entry.name === bestKey ? styles.best : undefined}>{m.format(v)}</span>;
        },
        sortValue: (r) => {
          const s = sliceOf(r.data, slice);
          return s ? m.get(s) : null;
        },
      }),
    ),
    {
      key: 'words',
      header: 'Words (gold)',
      width: '100px',
      align: 'right',
      mono: true,
      hideBelow: 'lg',
      render: (r) => {
        const s = sliceOf(r.data, slice);
        return s && s.mean_reply_words !== null ? `${formatFixed(s.mean_reply_words, 0)} (${s.gold_mean_reply_words === null ? '—' : formatFixed(s.gold_mean_reply_words, 0)})` : '—';
      },
      sortValue: (r) => sliceOf(r.data, slice)?.mean_reply_words,
    },
    { key: 'date', header: 'Date', width: '84px', muted: true, hideBelow: 'lg', render: (r) => formatDate(resultDate(r.entry.date)), sortValue: (r) => r.entry.date },
  ];

  return (
    <EvalSection
      id="dialogue"
      title="Dialogue LLM"
      subtitle={subtitle}
      entries={entries}
      command="codemix eval-dialogue --config configs/<llm>.yaml --rows data/synth/test.jsonl"
      description="Per config: how often the raw reply met the schema, emotion and action accuracy against the gold labels, language match with the caller and policy violations."
    >
      {parsed.length > 0 && metric && (
        <>
          <div className={styles.controls}>
            <Tabs
              aria-label="Metric"
              variant="pill"
              size="sm"
              tabs={METRICS.map((m) => ({ id: m.key, label: m.label }))}
              value={metric.key}
              onChange={setMetricKey}
            />
            {sliceOptions.length > 1 && (
              <Select aria-label="Slice" size="sm" options={sliceOptions} value={slice} onChange={(e) => setSlice(e.currentTarget.value as SliceKey)} />
            )}
          </div>

          <div className={styles.tiles}>
            {tileMetrics.map((m) => {
              const best = bestOn(parsed, m, slice);
              if (!best) return <StatTile key={m.key} label={m.label} value="—" />;
              const baseSlice = baseline ? sliceOf(baseline.data, slice) : null;
              const baseValue = baseSlice ? m.get(baseSlice) : null;
              const showDelta = baseline && baseValue !== null && best.run.entry.name !== baseline.entry.name;
              return (
                <StatTile
                  key={m.key}
                  label={`${m.higherIsBetter ? 'Best' : 'Lowest'} ${m.label.toLowerCase()}`}
                  value={m.format(best.value)}
                  tone={m.key === metric.key ? 'accent' : 'default'}
                  delta={showDelta ? { value: (best.value - baseValue) * 100, format: (v) => `${formatNumber(v, 1)} pts`, upIsGood: m.higherIsBetter, label: `vs ${baseline.data.config_name}` } : undefined}
                  hint={best.run.data.config_name}
                />
              );
            })}
          </div>

          <Block title={`${metric.label} per config`} hint={`${sliceLabel(slice)} · ${metric.higherIsBetter ? 'higher' : 'lower'} is better`}>
            <div className={styles.chart}>
              <BarChart
                title={`${metric.label} per dialogue config, ${sliceLabel(slice).toLowerCase()}`}
                description="Horizontal bars of the selected metric per config, best first."
                data={bars}
                valueLabel={metric.label}
                valueFormat={metric.format}
                tickFormat={metric.tickFormat}
                domainMax={metric.ratio ? 1 : undefined}
                emphasisKey={bestKey}
              />
            </div>
          </Block>
          <Block title="Every metric" hint={sliceLabel(slice)}>
            <TableFrame>
              <Table columns={columns} rows={parsed} rowKey={(r) => r.entry.name} defaultSort={{ key: metric.key, direction: metric.higherIsBetter ? 'desc' : 'asc' }} caption="Dialogue LLM runs" dense />
            </TableFrame>
          </Block>
        </>
      )}

      <UnknownResults entries={unknown} reason="The file did not match the dialogue report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
