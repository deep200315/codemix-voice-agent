import { useState } from 'react';

import { BarChart, type BarDatum } from '@/components/charts';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import { Tabs } from '@/components/Tabs/Tabs';
import type { ResultEntry } from '@/lib/api';
import { cx } from '@/lib/cx';
import { formatFixed, formatMs, formatNumber, formatPercent } from '@/lib/format';

import { Block, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { formatHours, type Parsed, parseTrain, shortModel, splitParsed, titleCase, type TrainAsrResult, type TrainLlmResult, type TrainPoint, type TrainResult } from '../results';
import { EvalSection } from '../Section';

interface DataStat {
  key: string;
  value: number;
}

function AsrTraining({ r }: { r: TrainAsrResult }) {
  const stats: DataStat[] = Object.entries(r.data).map(([key, value]) => ({ key, value }));
  const columns: Column<DataStat>[] = [
    { key: 'stat', header: 'Data', width: '240px', render: (s) => titleCase(s.key) },
    {
      key: 'value',
      header: 'Value',
      align: 'right',
      mono: true,
      render: (s) => (s.key.includes('hours') ? formatHours(s.value * 3600) : Number.isInteger(s.value) ? formatNumber(s.value, 0) : formatFixed(s.value, 2)),
    },
  ];
  const bv = r.best_valid;
  return (
    <>
      <div className={styles.tiles}>
        <StatTile label="Best validation WER" value={bv?.wer === null || bv?.wer === undefined ? '—' : formatPercent(bv.wer, 1)} tone="accent" hint={bv ? `step ${formatNumber(bv.step ?? 0, 0)} · ${formatNumber(bv.n_utterances ?? r.n_valid ?? 0, 0)} utterances` : undefined} />
        <StatTile label="Scoring WER" value={bv?.wer_scoring === null || bv?.wer_scoring === undefined ? '—' : formatPercent(bv.wer_scoring, 1)} hint="Spelling variants merged" />
        <StatTile label="Steps" value={r.steps === null ? '—' : formatNumber(r.steps, 0)} unit={r.total_steps === null ? undefined : `/ ${formatNumber(r.total_steps, 0)}`} hint={r.stop_reason ? titleCase(r.stop_reason) : undefined} />
        <StatTile label="Final train loss" value={r.final_train_loss === null ? '—' : formatFixed(r.final_train_loss, 3)} hint={bv?.loss === null || bv?.loss === undefined ? undefined : `best validation loss ${formatFixed(bv.loss, 3)}`} />
        <StatTile label="Wall time" value={formatHours(r.wall_s)} hint={r.base_model ? `LoRA on ${shortModel(r.base_model)}` : undefined} />
      </div>
      {stats.length > 0 && (
        <Block title="Training data" hint={r.output_dir ?? undefined}>
          <TableFrame>
            <Table columns={columns} rows={stats} rowKey={(s) => s.key} caption={`Training data for ${r.name}`} dense />
          </TableFrame>
        </Block>
      )}
    </>
  );
}

function LlmTraining({ r, name }: { r: TrainLlmResult; name: string }) {
  const best = r.best_val;
  const bars: BarDatum[] = r.val.map((p) => ({
    key: String(p.iteration),
    label: `it ${formatNumber(p.iteration, 0)}`,
    value: p.loss,
    detail: p.seconds === null ? undefined : [{ label: 'Eval time', value: formatMs(p.seconds * 1000) }],
  }));
  const columns: Column<TrainPoint>[] = [
    { key: 'iteration', header: 'Iteration', width: '120px', mono: true, render: (p) => formatNumber(p.iteration, 0), sortValue: (p) => p.iteration },
    {
      key: 'loss',
      header: 'Validation loss',
      width: '140px',
      align: 'right',
      mono: true,
      render: (p) => <span className={cx(best && p.iteration === best.iteration && styles.best)}>{formatFixed(p.loss, 3)}</span>,
      sortValue: (p) => p.loss,
    },
    { key: 'seconds', header: 'Eval time', width: '120px', align: 'right', mono: true, muted: true, hideBelow: 'md', render: (p) => (p.seconds === null ? '—' : formatMs(p.seconds * 1000)), sortValue: (p) => p.seconds },
  ];
  const trainable = r.trainable?.match(/^([^\s(]+)\s*\(?([^)]*)\)?/);
  return (
    <>
      <div className={styles.tiles}>
        <StatTile label="Best validation loss" value={best ? formatFixed(best.loss, 3) : '—'} tone="accent" hint={best ? `iteration ${formatNumber(best.iteration, 0)}` : undefined} />
        <StatTile label="Test loss" value={r.test_loss === null ? '—' : formatFixed(r.test_loss, 3)} unit={r.test_ppl === null ? undefined : `ppl ${formatFixed(r.test_ppl, 2)}`} />
        <StatTile label="Final train loss" value={r.final_train_loss === null ? '—' : formatFixed(r.final_train_loss, 3)} hint={r.train.length > 0 ? `${formatNumber(r.train.length, 0)} logged steps` : undefined} />
        <StatTile label="Trainable parameters" value={trainable?.[1] ?? r.trainable ?? '—'} size="sm" hint={trainable?.[2] || undefined} />
        <StatTile
          label="Wall time"
          value={formatHours(r.wall_s)}
          hint={`${formatNumber(r.checkpoints.length, 0)} checkpoints${(r.nan_losses ?? 0) > 0 ? ` · ${r.nan_losses} NaN losses` : ''}${(r.truncation_warnings ?? 0) > 0 ? ` · ${r.truncation_warnings} truncations` : ''}`}
        />
      </div>
      {r.val.length > 0 && (
        <div className={styles.split}>
          <Block title="Validation loss by iteration" hint="Lower is better">
            <div className={styles.chart}>
              <BarChart
                title={`Validation loss per evaluation during ${name}`}
                description="Horizontal bars of validation loss at each evaluated iteration; the best iteration is highlighted."
                data={bars}
                valueLabel="Validation loss"
                valueFormat={(v) => formatFixed(v, 3)}
                tickFormat={(v) => formatFixed(v, 1)}
                emphasisKey={best ? String(best.iteration) : null}
              />
            </div>
          </Block>
          <Block title="Evaluations" hint={r.log_path ?? undefined}>
            <TableFrame>
              <Table columns={columns} rows={r.val} rowKey={(p) => String(p.iteration)} caption={`Validation points for ${name}`} dense />
            </TableFrame>
          </Block>
        </div>
      )}
    </>
  );
}

function runName(run: Parsed<TrainResult>): string {
  return run.data.flavor === 'asr' ? run.data.name : run.entry.name.replace(/^train_/, '');
}

/** Training: the LoRA fine-tunes behind the improved ASR and dialogue systems. */
export function TrainSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseTrain);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const selected = parsed.find((r) => r.entry.name === selectedName) ?? parsed[0];

  const subtitle = selected
    ? selected.data.flavor === 'asr'
      ? `${runName(selected)}: ${formatNumber(selected.data.steps ?? 0, 0)} steps in ${formatHours(selected.data.wall_s)}, best validation WER ${selected.data.best_valid?.wer === null || selected.data.best_valid?.wer === undefined ? '—' : formatPercent(selected.data.best_valid.wer, 1)}.`
      : `${runName(selected)}: best validation loss ${selected.data.best_val ? formatFixed(selected.data.best_val.loss, 3) : '—'} in ${formatHours(selected.data.wall_s)}, test perplexity ${selected.data.test_ppl === null ? '—' : formatFixed(selected.data.test_ppl, 2)}.`
    : 'The LoRA fine-tuning runs behind the improved systems.';

  return (
    <EvalSection
      id="training"
      title="Training"
      subtitle={subtitle}
      entries={entries}
      command="codemix train-asr · codemix train-llm"
      description="Steps, losses, validation scores and wall time of the ASR and dialogue LoRA fine-tunes."
    >
      {parsed.length > 1 && selected && (
        <Tabs aria-label="Training run" variant="pill" size="sm" tabs={parsed.map((r) => ({ id: r.entry.name, label: runName(r) }))} value={selected.entry.name} onChange={setSelectedName} />
      )}
      {selected && (selected.data.flavor === 'asr' ? <AsrTraining key={selected.entry.name} r={selected.data} /> : <LlmTraining key={selected.entry.name} r={selected.data} name={runName(selected)} />)}
      <UnknownResults entries={unknown} reason="The file did not match either training report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
