import { useState } from 'react';

import { DEEMPHASIS_COLOR, GroupedBarChart, type GroupedCategory } from '@/components/charts';
import { StatTile } from '@/components/StatTile/StatTile';
import { type Column, Table } from '@/components/Table/Table';
import { Tabs } from '@/components/Tabs/Tabs';
import type { ResultEntry } from '@/lib/api';
import { cx } from '@/lib/cx';
import { formatFixed, formatNumber, formatPercent, formatSigned } from '@/lib/format';

import { Block, TableFrame } from '../Block';
import styles from '../EvalsPage.module.css';
import { UnknownResults } from '../KeyValueTable';
import { type Parsed, parseShadow, type ShadowResult, type ShadowSide, splitParsed } from '../results';
import { EvalSection } from '../Section';

const pct0 = (v: number) => formatPercent(v, 0);
const pct1 = (v: number) => formatPercent(v, 1);

interface ShadowMetric {
  key: keyof ShadowSide;
  /** Short, for chart rows. */
  label: string;
  /** What the rate counts, under the label in the table. */
  description: string;
  /** `null` when neither direction is better (words per reply). */
  upIsGood: boolean | null;
  rate: boolean;
}

const METRICS: readonly ShadowMetric[] = [
  { key: 'language_match', label: 'Language match', description: "Reply matches the caller's language mix", upIsGood: true, rate: true },
  { key: 'english_to_mixed', label: 'English to mixed', description: 'Pure English to a code-mixed caller', upIsGood: false, rate: true },
  { key: 'policy_violations', label: 'Policy violations', description: 'Replies the guard would reject', upIsGood: false, rate: true },
  { key: 'escalations', label: 'Escalations', description: 'Handed off to a human', upIsGood: null, rate: true },
  { key: 'cites_kb', label: 'Cites the KB', description: 'Reply cites at least one chunk', upIsGood: true, rate: true },
  { key: 'schema_leaks', label: 'Schema leaks', description: 'Schema syntax in the spoken text', upIsGood: false, rate: true },
  { key: 'mean_words', label: 'Words per reply', description: 'Mean reply length', upIsGood: null, rate: false },
];

function ShadowRun({ run }: { run: Parsed<ShadowResult> }) {
  const r = run.data;
  const fmt = (m: ShadowMetric, v: number | null) => (v === null ? '—' : m.rate ? pct1(v) : formatFixed(v, 1));

  const categories: GroupedCategory[] = METRICS.filter((m) => m.rate).map((m) => ({
    key: m.key,
    label: m.label,
    values: { logged: r.logged[m.key], shadow: r.shadow[m.key] },
    note: m.upIsGood === null ? undefined : m.upIsGood ? 'Higher is better' : 'Lower is better',
  }));

  const columns: Column<ShadowMetric>[] = [
    {
      key: 'metric',
      header: 'Metric',
      render: (m) => (
        <div className={styles.cellStack}>
          <span>{m.label}</span>
          <span className={styles.cellSub} title={m.description}>
            {m.description}
          </span>
        </div>
      ),
    },
    { key: 'logged', header: 'Logged', width: '88px', align: 'right', mono: true, render: (m) => fmt(m, r.logged[m.key]), sortValue: (m) => r.logged[m.key] },
    { key: 'shadow', header: 'Shadow', width: '88px', align: 'right', mono: true, render: (m) => fmt(m, r.shadow[m.key]), sortValue: (m) => r.shadow[m.key] },
    {
      key: 'delta',
      header: 'Change',
      width: '104px',
      align: 'right',
      mono: true,
      render: (m) => {
        const a = r.logged[m.key];
        const b = r.shadow[m.key];
        if (a === null || b === null) return <span className="faint">—</span>;
        const diff = b - a;
        const text = m.rate ? formatSigned(diff * 100, (v) => `${formatNumber(v, 1)} pts`) : formatSigned(diff, (v) => formatFixed(v, 1));
        const tone = m.upIsGood === null || Math.abs(diff) < 1e-9 ? styles.flat : diff > 0 === m.upIsGood ? styles.good : styles.bad;
        return <span className={cx(tone)}>{text}</span>;
      },
      sortValue: (m) => {
        const a = r.logged[m.key];
        const b = r.shadow[m.key];
        return a === null || b === null ? null : b - a;
      },
    },
  ];

  return (
    <>
      <div className={styles.tiles}>
        <StatTile label="Action agreement" value={r.agreement.action_match === undefined ? '—' : pct1(r.agreement.action_match)} tone="accent" hint="Candidate picked the same action as the logged reply" />
        <StatTile label="Emotion agreement" value={r.agreement.emotion_match === undefined ? '—' : pct1(r.agreement.emotion_match)} hint="Same emotion label" />
        <StatTile label="Text overlap" value={r.agreement.text_overlap === undefined ? '—' : pct1(r.agreement.text_overlap)} hint="Token overlap with the logged reply" />
        <StatTile
          label="Turns replayed"
          value={r.turns === null ? '—' : formatNumber(r.turns, 0)}
          hint={`${formatNumber(r.skipped ?? 0, 0)} skipped · ${formatNumber(r.errors ?? 0, 0)} candidate errors · ${formatNumber(r.shadow.n_mixed ?? 0, 0)} code-mixed callers`}
        />
      </div>

      <div className={styles.split}>
        <Block title="Logged against shadow" hint="Rates over the replayed turns">
          <div className={styles.chart}>
            <GroupedBarChart
              title={`Shadow replay of ${r.candidate} on ${r.baseline} traffic`}
              description="Grouped bars per metric: the logged system in gray next to the shadow candidate in the accent."
              series={[
                { key: 'logged', label: `Logged · ${r.baseline}`, color: DEEMPHASIS_COLOR },
                { key: 'shadow', label: `Shadow · ${r.candidate}`, color: 'var(--accent)' },
              ]}
              categories={categories}
              valueFormat={pct0}
              domainMax={1}
              barSize={12}
            />
          </div>
        </Block>
        <Block title="Side by side" hint={`Logged = ${r.baseline} · Shadow = ${r.candidate}`}>
          <TableFrame>
            <Table columns={columns} rows={METRICS} rowKey={(m) => m.key} caption={`Shadow replay of ${r.candidate} against ${r.baseline}`} dense />
          </TableFrame>
        </Block>
      </div>
    </>
  );
}

/** Shadow: a candidate system replayed on logged traffic, side by side with what was served. */
export function ShadowSection({ entries }: { entries: readonly ResultEntry[] }) {
  const { parsed, unknown } = splitParsed(entries, parseShadow);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const selected = parsed.find((r) => r.entry.name === selectedName) ?? parsed[0];

  const subtitle = selected
    ? `${selected.data.candidate} replayed on ${formatNumber(selected.data.turns ?? 0, 0)} ${selected.data.baseline} turns: language match ${pct0(selected.data.logged.language_match ?? 0)} → ${pct0(selected.data.shadow.language_match ?? 0)}, schema leaks ${pct0(selected.data.logged.schema_leaks ?? 0)} → ${pct0(selected.data.shadow.schema_leaks ?? 0)}.`
    : 'A candidate replayed on logged traffic, next to the replies that were actually served.';

  return (
    <EvalSection
      id="shadow"
      title="Shadow"
      subtitle={subtitle}
      entries={entries}
      command="codemix shadow --traffic data/traffic/server/turns.jsonl --candidate configs/<candidate>.yaml"
      description="Replays logged caller turns through a candidate config and compares its replies with the ones that were served."
    >
      {parsed.length > 1 && selected && (
        <Tabs
          aria-label="Shadow run"
          variant="pill"
          size="sm"
          tabs={parsed.map((r) => ({ id: r.entry.name, label: `${r.data.candidate} on ${r.data.baseline}` }))}
          value={selected.entry.name}
          onChange={setSelectedName}
        />
      )}
      {selected && <ShadowRun key={selected.entry.name} run={selected} />}
      <UnknownResults entries={unknown} reason="The file did not match the shadow report shape, so its fields are listed as is." />
    </EvalSection>
  );
}
