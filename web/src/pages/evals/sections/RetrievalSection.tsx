import { GroupedBarChart, type GroupedCategory, StackedBar, type StackRow, type StackSeries } from '@/components/charts';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import type { ResultEntry } from '@/lib/api';
import { formatDate, formatFixed, formatNumber, formatPercent } from '@/lib/format';

import { Block, NameCell, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { type Parsed, parseRag, type RagResult, resultDate, shortRetriever, splitParsed, titleCase } from '../results';
import { EvalSection } from '../Section';

const pct0 = (v: number) => formatPercent(v, 0);
const pct1 = (v: number) => formatPercent(v, 1);

/** Ordered ranks are a sequential scale: the accent fading toward the surface, gray for a miss. */
const RANK_SERIES: StackSeries[] = [
  { key: 'r1', label: 'Rank 1', color: 'var(--accent)' },
  { key: 'r2', label: 'Rank 2', color: 'color-mix(in srgb, var(--accent) 68%, var(--surface))' },
  { key: 'r3', label: 'Rank 3+', color: 'color-mix(in srgb, var(--accent) 40%, var(--surface))' },
  { key: 'miss', label: 'Missed', color: 'var(--text-faint)' },
];

interface RankCounts {
  r1: number;
  r2: number;
  r3: number;
  miss: number;
}

/** Where the first gold chunk landed, per query; `null` when the file carries no per-query rows. */
function rankCounts(run: RagResult): RankCounts | null {
  if (run.results.length === 0) return null;
  const values: RankCounts = { r1: 0, r2: 0, r3: 0, miss: 0 };
  for (const q of run.results) {
    if (q.rank === null) values.miss += 1;
    else if (q.rank <= 1) values.r1 += 1;
    else if (q.rank === 2) values.r2 += 1;
    else values.r3 += 1;
  }
  return values;
}

function rankRow(run: Parsed<RagResult>, label: (r: Parsed<RagResult>) => string): StackRow | null {
  const values = rankCounts(run.data);
  if (!values) return null;
  return { key: run.entry.name, label: label(run), values: { ...values }, note: `${formatNumber(run.data.results.length, 0)} queries` };
}

function rankShare(run: RagResult, pick: (c: RankCounts) => number): string {
  const counts = rankCounts(run);
  return counts ? pct0(pick(counts) / run.results.length) : '—';
}

/** Retrieval: recall@k per embedder and query slice. */
export function RetrievalSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseRag);
  const runs = [...parsed].sort((a, b) => b.data.overall.recall_at_k - a.data.overall.recall_at_k);
  const best = runs[0];
  const worst = runs[runs.length - 1];
  const k = best?.data.k ?? null;
  const kText = k === null ? 'k' : String(k);
  // Runs from several scenario packs (collections, delivery) are told apart by their scenario.
  const multiScenario = new Set(runs.map((r) => r.data.scenario)).size > 1;
  const label = (r: Parsed<RagResult>) => (multiScenario && r.data.scenario ? `${shortRetriever(r.data.retriever)} · ${r.data.scenario}` : shortRetriever(r.data.retriever));

  const subtitle =
    best && worst && best !== worst
      ? `Recall@${kText} ${pct0(worst.data.overall.recall_at_k)} → ${pct1(best.data.overall.recall_at_k)} from ${label(worst)} to ${label(best)} on ${formatNumber(best.data.overall.n_queries, 0)} ${best.data.scenario ?? ''} queries.`
      : best
        ? `Recall@${kText} ${pct1(best.data.overall.recall_at_k)} with ${label(best)} on ${formatNumber(best.data.overall.n_queries, 0)} queries.`
        : 'How often the cited chunk is among the top-k retrieved, per embedder and query language.';

  const sliceKeys = [...new Set(runs.flatMap((r) => Object.keys(r.data.slices)))];
  const series = runs.slice(0, 4).map((r) => ({ key: r.entry.name, label: label(r) }));
  const categories: GroupedCategory[] = [
    { key: 'all', label: 'All queries', values: Object.fromEntries(runs.slice(0, 4).map((r) => [r.entry.name, r.data.overall.recall_at_k])) },
    ...sliceKeys.map((key) => ({
      key,
      label: titleCase(key),
      values: Object.fromEntries(runs.slice(0, 4).map((r) => [r.entry.name, r.data.slices[key]?.recall_at_k ?? null])),
      note: best?.data.slices[key] ? `${formatNumber(best.data.slices[key]?.n_queries ?? 0, 0)} queries` : undefined,
    })),
  ];
  const rankRows = runs.map((r) => rankRow(r, label)).filter((r): r is StackRow => r !== null);

  const columns: Column<Parsed<RagResult>>[] = [
    { key: 'retriever', header: 'Retriever', width: '200px', render: (r) => <NameCell name={label(r)} sub={r.data.retriever} />, sortValue: (r) => r.data.retriever },
    { key: 'date', header: 'Date', width: '84px', muted: true, hideBelow: 'lg', render: (r) => formatDate(resultDate(r.entry.date)), sortValue: (r) => r.entry.date },
    { key: 'queries', header: 'Queries', width: '84px', align: 'right', mono: true, hideBelow: 'md', render: (r) => formatNumber(r.data.overall.n_queries, 0), sortValue: (r) => r.data.overall.n_queries },
    {
      key: 'recall',
      header: `Recall@${kText}`,
      width: '100px',
      align: 'right',
      mono: true,
      render: (r) => <span className={best && r.entry.name === best.entry.name ? styles.best : undefined}>{pct1(r.data.overall.recall_at_k)}</span>,
      sortValue: (r) => r.data.overall.recall_at_k,
    },
    { key: 'hit', header: `Hit@${kText}`, width: '90px', align: 'right', mono: true, hideBelow: 'md', render: (r) => (r.data.overall.hit_rate_at_k === null ? '—' : pct1(r.data.overall.hit_rate_at_k)), sortValue: (r) => r.data.overall.hit_rate_at_k },
    { key: 'mrr', header: 'MRR', width: '80px', align: 'right', mono: true, render: (r) => (r.data.overall.mrr === null ? '—' : formatFixed(r.data.overall.mrr, 3)), sortValue: (r) => r.data.overall.mrr },
    ...(rankRows.length > 0
      ? [
          { key: 'rank1', header: 'Rank 1', width: '84px', align: 'right', mono: true, hideBelow: 'md', render: (r) => rankShare(r.data, (c) => c.r1), sortValue: (r) => rankCounts(r.data)?.r1 } satisfies Column<Parsed<RagResult>>,
          { key: 'missed', header: 'Missed', width: '84px', align: 'right', mono: true, hideBelow: 'md', render: (r) => rankShare(r.data, (c) => c.miss), sortValue: (r) => rankCounts(r.data)?.miss } satisfies Column<Parsed<RagResult>>,
        ]
      : []),
    ...sliceKeys.map(
      (key): Column<Parsed<RagResult>> => ({
        key: `slice-${key}`,
        header: titleCase(key),
        width: '100px',
        align: 'right',
        mono: true,
        hideBelow: 'lg',
        render: (r) => {
          const s = r.data.slices[key];
          return s ? pct0(s.recall_at_k) : '—';
        },
        sortValue: (r) => r.data.slices[key]?.recall_at_k,
      }),
    ),
  ];

  return (
    <EvalSection
      id="retrieval"
      title="Retrieval"
      subtitle={subtitle}
      entries={entries}
      command="codemix eval-rag collections --embedder bge_m3"
      description="Recall, hit rate and MRR of the knowledge retriever on code-mixed eval queries, per embedder and query script."
    >
      {best && (
        <div className={styles.tiles}>
          <StatTile
            label={`Recall@${kText}`}
            value={pct1(best.data.overall.recall_at_k)}
            tone="accent"
            delta={worst && worst !== best ? { value: (best.data.overall.recall_at_k - worst.data.overall.recall_at_k) * 100, format: (v) => `${formatNumber(v, 1)} pts`, label: `vs ${label(worst)}` } : undefined}
            hint={label(best)}
          />
          <StatTile label={`Hit rate@${kText}`} value={best.data.overall.hit_rate_at_k === null ? '—' : pct1(best.data.overall.hit_rate_at_k)} hint="Queries with at least one gold chunk retrieved" />
          <StatTile label="MRR" value={best.data.overall.mrr === null ? '—' : formatFixed(best.data.overall.mrr, 3)} hint="Mean reciprocal rank of the first gold chunk" />
          <StatTile label="Eval queries" value={formatNumber(best.data.overall.n_queries, 0)} hint={[best.data.scenario, k === null ? null : `k = ${k}`].filter(Boolean).join(' · ') || undefined} />
        </div>
      )}

      {runs.length > 0 && (
        <div className={styles.split}>
          <Block title={`Recall@${kText} by query slice`} hint={series.length < runs.length ? `Best ${series.length} retrievers` : undefined}>
            <div className={styles.chart}>
              <GroupedBarChart
                title="Recall at k by query slice and retriever"
                description="Grouped bars of recall per query slice, one bar per retriever."
                series={series}
                categories={categories}
                valueFormat={pct0}
                domainMax={1}
              />
            </div>
          </Block>
          {rankRows.length > 0 && (
            <Block title="Where the first gold chunk ranked" hint="Share of queries · hover for the split">
              <div className={styles.chart}>
                <StackedBar title="Rank of the first gold chunk per retriever" series={RANK_SERIES} rows={rankRows} />
              </div>
            </Block>
          )}
        </div>
      )}

      {runs.length > 0 && (
        <Block title="All runs">
          <TableFrame>
            <Table columns={columns} rows={parsed} rowKey={(r) => r.entry.name} defaultSort={{ key: 'recall', direction: 'desc' }} caption="Retrieval runs" dense />
          </TableFrame>
        </Block>
      )}

      <UnknownResults entries={unknown} reason="The file did not match the retrieval report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
