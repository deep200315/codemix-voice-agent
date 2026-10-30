import { useState } from 'react';

import { seriesColor, StackedBar, type StackRow, type StackSeries } from '@/components/charts';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import { Tabs } from '@/components/Tabs/Tabs';
import type { Action, Lang, ResultEntry } from '@/lib/api';
import { ACTIONS, EMOTIONS, LANGS } from '@/lib/api';
import { ACTION_LABELS, EMOTION_COLORS, EMOTION_LABELS, LANG_LABELS } from '@/lib/colors';
import { formatFixed, formatNumber, formatPercent } from '@/lib/format';

import { Block, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { type Parsed, parseSynth, splitParsed, type SynthResult, type SynthSplit, titleCase } from '../results';
import { EvalSection } from '../Section';

const pct0 = (v: number) => formatPercent(v, 0);

function keysOf(...splits: Record<string, number>[]): string[] {
  return [...new Set(splits.flatMap((s) => Object.keys(s)))];
}

/** Known labels keep their console colors and names; anything new gets the next series slot. */
function langSeries(keys: string[]): StackSeries[] {
  const known = LANGS.filter((l) => keys.includes(l));
  const rest = keys.filter((k) => !(LANGS as readonly string[]).includes(k));
  return [...known, ...rest].map((k, i) => ({ key: k, label: LANG_LABELS[k as Lang] ?? k, color: seriesColor(i) }));
}

function emotionSeries(keys: string[]): StackSeries[] {
  const known = EMOTIONS.filter((e) => keys.includes(e));
  const rest = keys.filter((k) => !(EMOTIONS as readonly string[]).includes(k));
  return [
    ...known.map((e) => ({ key: e, label: EMOTION_LABELS[e], color: EMOTION_COLORS[e] })),
    ...rest.map((k, i) => ({ key: k, label: titleCase(k), color: seriesColor(i) })),
  ];
}

function actionSeries(keys: string[]): StackSeries[] {
  const known = ACTIONS.filter((a) => keys.includes(a));
  const rest = keys.filter((k) => !(ACTIONS as readonly string[]).includes(k));
  return [...known, ...rest].map((k, i) => ({ key: k, label: ACTION_LABELS[k as Action] ?? titleCase(k), color: seriesColor(i) }));
}

function splitRows(r: SynthResult, pick: (s: SynthSplit) => Record<string, number>): StackRow[] {
  return [
    { key: 'train', label: 'Train', values: pick(r.train), note: `${formatNumber(r.train.rows, 0)} rows` },
    { key: 'test', label: 'Test', values: pick(r.test), note: `${formatNumber(r.test.rows, 0)} rows` },
  ];
}

interface SituationRow {
  key: string;
  train: number;
  test: number;
}

function SynthRun({ run }: { run: Parsed<SynthResult> }) {
  const r = run.data;
  const situations: SituationRow[] = keysOf(r.train.by_situation, r.test.by_situation)
    .sort()
    .map((key) => ({ key, train: r.train.by_situation[key] ?? 0, test: r.test.by_situation[key] ?? 0 }));

  const columns: Column<SituationRow>[] = [
    { key: 'situation', header: 'Situation', width: '220px', render: (s) => titleCase(s.key), sortValue: (s) => s.key },
    { key: 'train', header: 'Train', width: '120px', align: 'right', mono: true, render: (s) => `${formatNumber(s.train, 0)} · ${r.train.rows ? pct0(s.train / r.train.rows) : '—'}`, sortValue: (s) => s.train },
    { key: 'test', header: 'Test', width: '120px', align: 'right', mono: true, render: (s) => `${formatNumber(s.test, 0)} · ${r.test.rows ? pct0(s.test / r.test.rows) : '—'}`, sortValue: (s) => s.test },
  ];

  return (
    <>
      <div className={styles.tiles}>
        <StatTile label="Train rows" value={formatNumber(r.train.rows, 0)} tone="accent" hint={`${formatNumber(r.train.dialogues ?? 0, 0)} dialogues · ${formatNumber(r.train.templates ?? 0, 0)} templates`} />
        <StatTile label="Test rows" value={formatNumber(r.test.rows, 0)} hint={`${formatNumber(r.test.dialogues ?? 0, 0)} dialogues · ${formatNumber(r.test.templates ?? 0, 0)} templates`} />
        <StatTile
          label="Shared templates"
          value={r.shared_templates === null ? '—' : formatNumber(r.shared_templates, 0)}
          tone={r.shared_templates === null ? 'default' : r.shared_templates === 0 ? 'ok' : 'danger'}
          hint={r.shared_templates === 0 ? 'No template leaks from train into test' : 'Templates in both splits inflate the test score'}
        />
        <StatTile label="Rejected by the gate" value={r.rejected === null ? '—' : formatNumber(r.rejected, 0)} hint="Generated dialogues that failed the quality checks" />
        <StatTile
          label="Replies citing the KB"
          value={r.train.cited_share === null ? '—' : pct0(r.train.cited_share)}
          unit={r.test.cited_share === null ? undefined : `/ ${pct0(r.test.cited_share)} test`}
          hint={r.train.mean_history_turns === null ? undefined : `${formatFixed(r.train.mean_history_turns, 1)} history turns on average`}
        />
      </div>

      <div className={styles.splitEven}>
        <Block title="Language mix" hint="Train and test">
          <div className={styles.chart}>
            <StackedBar title="Language mix of the synthetic dialogues" series={langSeries(keysOf(r.train.by_lang, r.test.by_lang))} rows={splitRows(r, (s) => s.by_lang)} showLabels />
          </div>
        </Block>
        <Block title="Reply actions">
          <div className={styles.chart}>
            <StackedBar title="Action labels of the synthetic replies" series={actionSeries(keysOf(r.train.by_action, r.test.by_action))} rows={splitRows(r, (s) => s.by_action)} showLabels />
          </div>
        </Block>
      </div>

      <Block title="Reply emotions">
        <div className={styles.chart}>
          <StackedBar title="Emotion labels of the synthetic replies" series={emotionSeries(keysOf(r.train.by_emotion, r.test.by_emotion))} rows={splitRows(r, (s) => s.by_emotion)} showLabels />
        </div>
      </Block>

      {situations.length > 0 && (
        <Block title="Situations" hint="Count · share of the split">
          <TableFrame>
            <Table columns={columns} rows={situations} rowKey={(s) => s.key} caption="Synthetic dialogues by situation" dense />
          </TableFrame>
        </Block>
      )}
    </>
  );
}

/** Data: the synthetic dialogue splits and their label balance. */
export function SynthSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseSynth);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const selected = parsed.find((r) => r.entry.name === selectedName) ?? parsed[0];

  const subtitle = selected
    ? `${formatNumber(selected.data.train.rows, 0)} training and ${formatNumber(selected.data.test.rows, 0)} test rows, split by template${selected.data.shared_templates === 0 ? ' with no overlap' : ''}.`
    : 'The synthetic dialogue splits the dialogue LLM is trained and tested on.';

  return (
    <EvalSection
      id="data"
      title="Data"
      subtitle={subtitle}
      entries={entries}
      command="codemix synth-gate"
      description="Rows, dialogues and label balance of the synthetic train and test splits, and the quality gate's rejections."
    >
      {parsed.length > 1 && selected && (
        <Tabs aria-label="Dataset" variant="pill" size="sm" tabs={parsed.map((r) => ({ id: r.entry.name, label: r.entry.name.replace(/^synth_/, '') }))} value={selected.entry.name} onChange={setSelectedName} />
      )}
      {selected && <SynthRun key={selected.entry.name} run={selected} />}
      <UnknownResults entries={unknown} reason="The file did not match the synthetic data report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
