import { BarChart, type BarDatum, GroupedBarChart, type GroupedCategory, Legend, SERIES_COLORS, StackedBar, type StackSeries } from '@/components/charts';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import type { ResultEntry } from '@/lib/api';
import { formatDate, formatFixed, formatNumber, formatPercent } from '@/lib/format';

import { Block, NameCell, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { type AsrResult, asrStory, baseName, formatHours, type Parsed, parseAsr, resultDate, shortModel, splitParsed, titleCase } from '../results';
import { EvalSection } from '../Section';

const ERROR_SERIES: StackSeries[] = [
  { key: 'substitutions', label: 'Substitutions', color: SERIES_COLORS[0] ?? 'var(--accent)' },
  { key: 'deletions', label: 'Deletions', color: SERIES_COLORS[1] ?? 'var(--info)' },
  { key: 'insertions', label: 'Insertions', color: SERIES_COLORS[2] ?? 'var(--stage-route)' },
];

const pct0 = (v: number) => formatPercent(v, 0);
const pct1 = (v: number) => formatPercent(v, 1);

/** Slices worth charting: the manifest-wide one repeats `overall`. */
function chartedSlices(runs: readonly Parsed<AsrResult>[]): string[] {
  const keys = new Set<string>();
  for (const run of runs) for (const key of Object.keys(run.data.slices)) keys.add(key);
  return [...keys].filter((key) => {
    const everyRunRepeatsOverall = runs.every((r) => r.data.slices[key]?.wer === r.data.overall.wer && r.data.slices[key]?.n_utterances === r.data.overall.n_utterances);
    return !everyRunRepeatsOverall;
  });
}

/** ASR: word error rate per system, with the baseline -> best story up front. */
export function AsrSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseAsr);
  // Worst first, so the chart walks down from the baseline to the best run.
  const runs = [...parsed].sort((a, b) => b.data.overall.wer - a.data.overall.wer);
  const story = asrStory(parsed);
  const best = story?.best;
  const baseline = story?.baseline;

  const subtitle = story
    ? `WER ${pct0(story.baseline.data.overall.wer)} → ${pct1(story.best.data.overall.wer)} from ${story.baseline.data.config_name} to ${story.best.data.config_name} on ${baseName(story.best.data.manifest)}.`
    : 'Word error rate per system on the MUCS Hinglish test set.';

  const bars: BarDatum[] = runs.map((run) => ({
    key: run.entry.name,
    label: run.data.config_name,
    value: run.data.overall.wer,
    detail: [
      { label: 'Scoring WER', value: run.data.overall.wer_scoring === null ? '—' : pct1(run.data.overall.wer_scoring) },
      { label: 'CER', value: run.data.overall.cer === null ? '—' : pct1(run.data.overall.cer) },
      { label: 'Looping clips', value: run.data.looping_clips === null ? '—' : formatNumber(run.data.looping_clips, 0) },
    ],
  }));

  const sliceKeys = chartedSlices(parsed);
  const sliceSeries = [...parsed].sort((a, b) => a.data.overall.wer - b.data.overall.wer).slice(0, 4);
  const sliceCategories: GroupedCategory[] = sliceKeys.map((key) => ({
    key,
    label: titleCase(key),
    values: Object.fromEntries(sliceSeries.map((run) => [run.entry.name, run.data.slices[key]?.wer ?? null])),
    note: sliceSeries[0]?.data.slices[key] ? `${formatNumber(sliceSeries[0].data.slices[key]?.n_utterances ?? 0, 0)} utterances` : undefined,
  }));

  const columns: Column<Parsed<AsrResult>>[] = [
    {
      key: 'system',
      header: 'System',
      width: '200px',
      render: (r) => <NameCell name={r.data.config_name} sub={shortModel(r.data.model)} />,
      sortValue: (r) => r.data.config_name,
    },
    { key: 'date', header: 'Date', width: '84px', muted: true, hideBelow: 'lg', render: (r) => formatDate(resultDate(r.entry.date)), sortValue: (r) => r.entry.date },
    {
      key: 'wer',
      header: 'WER',
      width: '84px',
      align: 'right',
      mono: true,
      render: (r) => <span className={best && r.entry.name === best.entry.name ? styles.best : undefined}>{pct1(r.data.overall.wer)}</span>,
      sortValue: (r) => r.data.overall.wer,
    },
    { key: 'scoring', header: 'Scoring WER', width: '110px', align: 'right', mono: true, hideBelow: 'md', render: (r) => (r.data.overall.wer_scoring === null ? '—' : pct1(r.data.overall.wer_scoring)), sortValue: (r) => r.data.overall.wer_scoring },
    { key: 'cer', header: 'CER', width: '80px', align: 'right', mono: true, hideBelow: 'lg', render: (r) => (r.data.overall.cer === null ? '—' : pct1(r.data.overall.cer)), sortValue: (r) => r.data.overall.cer },
    {
      key: 'loops',
      header: 'Loops',
      width: '120px',
      align: 'right',
      mono: true,
      hideBelow: 'md',
      render: (r) =>
        r.data.looping_clips === null ? (
          '—'
        ) : (
          <div className={styles.cellStack}>
            <span>{formatNumber(r.data.looping_clips, 0)}</span>
            {r.data.loop_insertion_share !== null && <span className={styles.cellSub}>{pct0(r.data.loop_insertion_share)} of WER</span>}
          </div>
        ),
      sortValue: (r) => r.data.looping_clips,
    },
    { key: 'noloops', header: 'WER w/o loops', width: '120px', align: 'right', mono: true, hideBelow: 'lg', render: (r) => (r.data.wer_without_loops === null ? '—' : pct1(r.data.wer_without_loops)), sortValue: (r) => r.data.wer_without_loops },
    { key: 'rtf', header: 'RTF', width: '72px', align: 'right', mono: true, hideBelow: 'lg', render: (r) => (r.data.rtf === null ? '—' : formatFixed(r.data.rtf, 2)), sortValue: (r) => r.data.rtf },
    {
      key: 'errors',
      header: 'Errors',
      width: '160px',
      hideBelow: 'md',
      render: (r) => {
        const e = r.data.overall.errors;
        if (!e) return <span className="faint">—</span>;
        return (
          <div className={styles.cellChart}>
            <StackedBar
              title={`Error composition for ${r.data.config_name}`}
              series={ERROR_SERIES}
              rows={[{ key: r.entry.name, label: r.data.config_name, values: { substitutions: e.substitutions, deletions: e.deletions, insertions: e.insertions } }]}
              compact
            />
          </div>
        );
      },
    },
  ];

  return (
    <EvalSection
      id="asr"
      title="ASR"
      subtitle={subtitle}
      entries={entries}
      command="codemix eval-asr data/manifests/mucs_hi-en_test.jsonl --config configs/<asr>.yaml"
      description="Word error rate per ASR system on the held-out manifest, with code-mixed and monolingual slices."
    >
      {best && baseline && (
        <div className={styles.tiles}>
          <StatTile
            label="Best WER"
            value={pct1(best.data.overall.wer)}
            tone="accent"
            delta={best.entry.name !== baseline.entry.name ? { value: story.deltaPts, format: (v) => `${formatNumber(v, 1)} pts`, upIsGood: false, label: `vs ${baseline.data.config_name}` } : undefined}
            hint={`${best.data.config_name} · ${shortModel(best.data.model)}`}
          />
          <StatTile label="Scoring WER" value={best.data.overall.wer_scoring === null ? '—' : pct1(best.data.overall.wer_scoring)} hint="Spelling variants merged before scoring" />
          <StatTile
            label="Looping clips"
            value={best.data.looping_clips === null ? '—' : formatNumber(best.data.looping_clips, 0)}
            unit={`/ ${formatNumber(best.data.overall.n_utterances, 0)}`}
            delta={
              best.data.looping_clips !== null && baseline.data.looping_clips !== null && best.entry.name !== baseline.entry.name
                ? { value: best.data.looping_clips - baseline.data.looping_clips, format: (v) => formatNumber(v, 0), upIsGood: false, label: `vs ${baseline.data.config_name}` }
                : undefined
            }
            hint={best.data.loop_insertion_share === null ? undefined : `${pct1(best.data.loop_insertion_share)} of the WER comes from loops`}
          />
          <StatTile label="Real-time factor" value={best.data.rtf === null ? '—' : formatFixed(best.data.rtf, 2)} hint="Compute seconds per audio second" />
          <StatTile
            label="Test set"
            value={formatNumber(best.data.overall.n_utterances, 0)}
            unit="utterances"
            hint={`${formatHours(best.data.overall.audio_s)} of audio · ${baseName(best.data.manifest)}`}
          />
        </div>
      )}

      {runs.length > 0 && (
        <div className={styles.split}>
          <Block title="Word error rate per system" hint="Lower is better · 100% is one error per word">
            <div className={styles.chart}>
              <BarChart
                title="Word error rate per ASR system"
                description="Horizontal bars of overall WER per system; the best system is highlighted."
                data={bars}
                valueLabel="WER"
                valueFormat={pct1}
                tickFormat={pct0}
                emphasisKey={best?.entry.name ?? null}
                references={[{ value: 1, label: '100%' }]}
                rowHeight={52}
              />
            </div>
          </Block>
          {sliceCategories.length > 0 && sliceSeries.length > 0 && (
            <Block title="WER by slice" hint={sliceSeries.length < parsed.length ? `Best ${sliceSeries.length} systems` : 'Every system'}>
              <div className={styles.chart}>
                <GroupedBarChart
                  title="Word error rate by slice and system"
                  description="Grouped bars of WER per slice, one bar per system."
                  series={sliceSeries.map((run) => ({ key: run.entry.name, label: run.data.config_name }))}
                  categories={sliceCategories}
                  valueFormat={pct0}
                />
              </div>
            </Block>
          )}
        </div>
      )}

      {runs.length > 0 && (
        <Block title="All runs" hint={<Legend items={ERROR_SERIES} />}>
          <TableFrame>
            <Table columns={columns} rows={parsed} rowKey={(r) => r.entry.name} defaultSort={{ key: 'wer', direction: 'asc' }} caption="ASR runs" dense />
          </TableFrame>
        </Block>
      )}

      <UnknownResults entries={unknown} reason="The file did not match the ASR report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
