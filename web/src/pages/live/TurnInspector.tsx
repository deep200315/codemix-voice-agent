import { Check, ChevronDown, Copy } from 'lucide-react';
import { type ReactNode, useEffect, useId, useMemo, useState } from 'react';

import { Chip } from '@/components/Chip/Chip';
import { EmptyState } from '@/components/EmptyState/EmptyState';
import { IconButton } from '@/components/IconButton/IconButton';
import { Skeleton } from '@/components/Skeleton/Skeleton';
import { type TabItem, TabPanel, Tabs } from '@/components/Tabs/Tabs';
import { attrList, type Chunk, type StageSpan, type Trace } from '@/lib/api';
import { ROUTE_LABELS, ROUTE_TONES, STAGE_BUDGET_MS, STAGE_COLORS, STAGE_LABELS, TOTAL_BUDGET_MS } from '@/lib/colors';
import { cx } from '@/lib/cx';
import { formatFixed, formatMs, formatNumber } from '@/lib/format';
import { shortId } from '@/lib/ids';

import { copyText } from '@/lib/clipboard';
import { errorTitle, firstAudioFromTurnStartMs, firstAudioMs, lastSpan, spansOf, type ThreadTurn, type TurnStatus, turnRoute } from './turn';
import styles from './TurnInspector.module.css';
import { useChunks } from './useChunks';

export type InspectorTab = 'timeline' | 'retrieval' | 'routing' | 'raw';

export interface TurnInspectorProps {
  /** The turn to inspect (plain data, see ./turn.ts); `null` renders the empty state. */
  turn: ThreadTurn | null;
  /** How many turns the call has, for "Turn 3 of 5". */
  turnCount?: number;
  /** System name for the Retrieval tab's chunk text (`/v1/kb?ids=&config=`). */
  config?: string;
  defaultTab?: InspectorTab;
  /** Sizes with `display: flex; flex-direction: column`: give it a bounded height and the active
   * panel scrolls inside the frame. */
  className?: string;
}

// Lookups that tolerate a stage name this build does not know yet.
const STAGE_LABEL: Record<string, string | undefined> = STAGE_LABELS;
const STAGE_COLOR: Record<string, string | undefined> = STAGE_COLORS;
const STAGE_BUDGET: Record<string, number | undefined> = STAGE_BUDGET_MS;

const WAITING: Record<TurnStatus, string> = {
  transcribing: 'the recording is being transcribed',
  thinking: 'the agent is thinking',
  synthesizing: 'the voice is being synthesized',
  speaking: 'the reply is being spoken',
  done: '',
  error: '',
};

function stageLabel(stage: string): string {
  return STAGE_LABEL[stage] ?? stage.toUpperCase();
}

function text(value: unknown): string | null {
  if (value === undefined || value === null || value === '') return null;
  return String(value);
}

/** Timeline, Retrieval, Routing and Raw for one turn, driven by its trace. Plain data in: the
 * live page and the call detail page both use it. */
export function TurnInspector({ turn, turnCount, config, defaultTab = 'timeline', className }: TurnInspectorProps) {
  const [tab, setTab] = useState<InspectorTab>(defaultTab);
  const idPrefix = useId();
  const trace = turn?.trace ?? null;
  const retrieved = attrList(lastSpan(trace, 'rag'), 'chunk_ids').length;
  const route = turn ? turnRoute(turn) : null;
  const tabs: TabItem<InspectorTab>[] = [
    { id: 'timeline', label: 'Timeline' },
    { id: 'retrieval', label: 'Retrieval', count: retrieved || undefined },
    { id: 'routing', label: 'Routing' },
    { id: 'raw', label: 'Raw' },
  ];

  return (
    <section className={cx(styles.root, className)} aria-label="Turn inspector">
      <header className={styles.head}>
        <div className={styles.heading}>
          <h2 className={styles.title}>Inspector</h2>
          <p className={styles.subtitle}>
            {turn ? (
              <>
                Turn {turn.index}
                {turnCount ? ` of ${turnCount}` : ''}
                {trace && (
                  <>
                    {' · trace '}
                    <span className="mono" title={trace.trace_id}>
                      {shortId(trace.trace_id)}
                    </span>
                  </>
                )}
              </>
            ) : (
              'No turn selected'
            )}
          </p>
        </div>
        {route && (
          <Chip size="sm" tone={ROUTE_TONES[route]} dot>
            {ROUTE_LABELS[route]}
          </Chip>
        )}
      </header>
      <Tabs tabs={tabs} value={tab} onChange={setTab} idPrefix={idPrefix} size="sm" aria-label="Inspector sections" className={styles.tabs} />
      {tabs.map((t) => (
        <TabPanel key={t.id} idPrefix={idPrefix} id={t.id} active={tab === t.id} className={styles.panel}>
          <PanelBody tab={t.id} turn={turn} config={config} />
        </TabPanel>
      ))}
    </section>
  );
}

function PanelBody({ tab, turn, config }: { tab: InspectorTab; turn: ThreadTurn | null; config?: string }) {
  if (!turn) return <EmptyState size="sm" title="No turn yet" body="Send a turn; its stages, retrieval and routing show up here." />;
  if (turn.status === 'error' && turn.error) return <EmptyState size="sm" tone="danger" title={errorTitle(turn.error)} body={turn.error.message} />;
  if (turn.trace === undefined) return <EmptyState size="sm" title="Waiting for the trace" body={`It arrives with the turn's last event; right now ${WAITING[turn.status]}.`} />;
  if (turn.trace === null) return <EmptyState size="sm" title="No trace" body="This turn was logged before traces were kept, so there is nothing to inspect." />;
  switch (tab) {
    case 'timeline':
      return <Timeline trace={turn.trace} />;
    case 'retrieval':
      return <Retrieval turn={turn} trace={turn.trace} config={config} />;
    case 'routing':
      return <Routing turn={turn} trace={turn.trace} />;
    case 'raw':
      return <RawJson trace={turn.trace} />;
  }
}

// ---- Timeline -------------------------------------------------------------------------------

function pct(ratio: number): string {
  return `${Math.max(0, Math.min(100, ratio * 100)).toFixed(2)}%`;
}

function Timeline({ trace }: { trace: Trace }) {
  const total = trace.total_ms;
  const overTotal = total > TOTAL_BUDGET_MS;
  const stackScale = Math.max(total, TOTAL_BUDGET_MS, 1);
  const rowScale = Math.max(1, ...trace.spans.map((s) => Math.max(s.ms, STAGE_BUDGET[s.stage] ?? 0)));
  const cold = trace.spans.filter((s) => s.cold).length;
  const counts = new Map<string, number>();
  for (const s of trace.spans) counts.set(s.stage, (counts.get(s.stage) ?? 0) + 1);
  const seen = new Map<string, number>();
  // Streamed TTS: the span's ms is the whole synthesis; the first frame left at first_audio_ms.
  const firstAudio = firstAudioMs(trace);
  const firstAudioFromStart = firstAudioFromTurnStartMs(trace);
  const lastTts = trace.spans.map((s) => s.stage).lastIndexOf('tts');

  return (
    <div className={styles.timeline}>
      <div className={styles.totals}>
        <div className={cx(styles.total, 'display display-md', overTotal && styles.over)}>
          {formatMs(total)}
          <span className={styles.totalUnit}>/ {formatNumber(TOTAL_BUDGET_MS, 0)} ms budget</span>
        </div>
        <div className={styles.totalMeta}>
          {cold ? `${cold} cold ${cold === 1 ? 'stage' : 'stages'}` : 'all warm'} · {trace.spans.length} {trace.spans.length === 1 ? 'span' : 'spans'}
        </div>
      </div>

      <div className={styles.stack} role="img" aria-label={`Stages in order, ${formatMs(total)} in total against a ${formatNumber(TOTAL_BUDGET_MS, 0)} ms budget`}>
        {trace.spans.map((s, i) => (
          <span key={i} className={styles.stackSeg} style={{ width: pct(s.ms / stackScale), background: STAGE_COLOR[s.stage] ?? 'var(--text-faint)' }} title={`${stageLabel(s.stage)} ${formatMs(s.ms)}`} />
        ))}
        <span className={styles.budgetTick} style={{ left: pct(TOTAL_BUDGET_MS / stackScale) }} aria-hidden="true">
          <span className={styles.tickLabel}>{formatNumber(TOTAL_BUDGET_MS, 0)} ms</span>
        </span>
      </div>

      <ol className={styles.rows} aria-label="Stage spans">
        {trace.spans.map((s, i) => {
          const budget = STAGE_BUDGET[s.stage];
          const over = budget !== undefined && s.ms > budget;
          const nth = (seen.get(s.stage) ?? 0) + 1;
          seen.set(s.stage, nth);
          const repeated = (counts.get(s.stage) ?? 0) > 1;
          const firstAudioHere = firstAudio !== null && i === lastTts ? firstAudio : null;
          const detail = `${stageLabel(s.stage)} · ${formatMs(s.ms)}${budget !== undefined ? ` · budget ${budget} ms` : ''} · ${s.cold ? 'cold' : 'warm'}${s.model_version ? ` · ${s.model_version}` : ''}${firstAudioHere !== null ? ` · first audio at ${formatMs(firstAudioHere)}` : ''}`;
          return (
            <li key={i} className={styles.row} title={detail}>
              <span className={styles.rowLabel}>
                {stageLabel(s.stage)}
                {repeated && <span className={styles.again}>{nth === 1 ? '1st' : nth === 2 ? '2nd' : `${nth}th`}</span>}
              </span>
              <span className={styles.track}>
                <span className={styles.bar} style={{ width: pct(s.ms / rowScale), background: STAGE_COLOR[s.stage] ?? 'var(--text-faint)' }} />
                {budget !== undefined && <span className={styles.tick} style={{ left: pct(budget / rowScale) }} />}
                {firstAudioHere !== null && <span className={styles.firstAudioTick} style={{ left: pct(firstAudioHere / rowScale) }} aria-hidden="true" />}
              </span>
              <span className={cx(styles.ms, 'mono', over && styles.overMs)}>
                {formatMs(s.ms)}
                {over && <span className="sr-only"> over budget</span>}
              </span>
              <span className={cx(styles.flag, s.cold && styles.cold)}>{s.cold ? 'cold' : 'warm'}</span>
            </li>
          );
        })}
      </ol>
      {firstAudio !== null && (
        <p className={styles.firstAudio}>
          <span className={styles.firstAudioMark} aria-hidden="true" />
          <span className={styles.firstAudioLabel}>{`first audio at ${formatMs(firstAudio)}`}</span>
          <span className={styles.firstAudioNote}>
            {[firstAudioFromStart !== null ? `${formatMs(firstAudioFromStart)} into the turn` : '', 'TTS streamed a sentence at a time; the caller heard this one while the rest was synthesized']
              .filter(Boolean)
              .map((part) => `· ${part}`)
              .join(' ')}
          </span>
        </p>
      )}
      <p className={styles.legend}>Bars share one scale; the tick on a row is that stage's plan budget{firstAudio !== null ? ', the accent tick on TTS its first audio frame' : ''}.</p>
    </div>
  );
}

// ---- Retrieval ------------------------------------------------------------------------------

function parseScore(value: unknown): number | null {
  const n = typeof value === 'number' ? value : Number.parseFloat(String(value));
  return Number.isFinite(n) ? n : null;
}

function Retrieval({ turn, trace, config }: { turn: ThreadTurn; trace: Trace; config?: string }) {
  const rag = lastSpan(trace, 'rag');
  const ids = attrList(rag, 'chunk_ids').map(String);
  const scores = attrList(rag, 'scores').map(parseScore);
  const citations = turn.reply?.citations ?? [];
  const cited = new Set(citations);
  const uncited = citations.filter((id) => !ids.includes(id));
  const lookup = useChunks([...ids, ...uncited], config, rag !== undefined);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});

  if (!rag) return <EmptyState size="sm" title="No retrieval" body="The router answered without the knowledge base, or this system has no retriever." />;
  if (ids.length === 0 && uncited.length === 0) return <EmptyState size="sm" title="Nothing retrieved" body="The retriever returned no chunks for this turn." />;

  const maxScore = Math.max(0, ...scores.map((s) => s ?? 0));
  const toggle = (id: string) => setExpanded((prev) => ({ ...prev, [id]: !prev[id] }));

  return (
    <div className={styles.retrieval}>
      <p className={styles.summary}>
        {ids.length} retrieved · {citations.length} cited
        {rag.model_version && (
          <>
            {' · '}
            <span className="mono" title="Embedder">
              {rag.model_version}
            </span>
          </>
        )}
      </p>
      <ol className={styles.chunks} aria-label="Retrieved chunks">
        {ids.map((id, i) => (
          <ChunkRow
            key={`${id}-${i}`}
            rank={i + 1}
            id={id}
            score={scores[i] ?? null}
            maxScore={maxScore}
            cited={cited.has(id)}
            chunk={lookup.chunks[id]}
            loading={lookup.loading}
            expanded={Boolean(expanded[id])}
            onToggle={() => toggle(id)}
          />
        ))}
      </ol>
      {uncited.length > 0 && (
        <div>
          <p className={styles.extraTitle}>Cited but not retrieved</p>
          <ol className={styles.chunks} aria-label="Citations outside the retrieved set">
            {uncited.map((id, i) => (
              <ChunkRow
                key={`${id}-${i}`}
                rank={ids.length + i + 1}
                id={id}
                score={null}
                maxScore={maxScore}
                cited
                chunk={lookup.chunks[id]}
                loading={lookup.loading}
                expanded={Boolean(expanded[id])}
                onToggle={() => toggle(id)}
              />
            ))}
          </ol>
        </div>
      )}
      {lookup.error !== null && (
        <p className={styles.loadError}>
          Could not load the chunk text.{' '}
          <button type="button" className={styles.retryLink} onClick={lookup.retry}>
            Retry
          </button>
        </p>
      )}
    </div>
  );
}

function ChunkRow({
  rank,
  id,
  score,
  maxScore,
  cited,
  chunk,
  loading,
  expanded,
  onToggle,
}: {
  rank: number;
  id: string;
  score: number | null;
  maxScore: number;
  cited: boolean;
  chunk: Chunk | null | undefined;
  loading: boolean;
  expanded: boolean;
  onToggle: () => void;
}) {
  return (
    <li className={cx(styles.chunk, cited && styles.chunkCited)}>
      <button type="button" className={styles.chunkHead} onClick={onToggle} aria-expanded={expanded} aria-label={`${expanded ? 'Collapse' : 'Expand'} chunk ${id}`}>
        <span className={cx(styles.rank, 'mono')}>{rank}</span>
        <span className={cx(styles.chunkId, 'mono')}>{id}</span>
        {cited && (
          <Chip size="sm" tone="accent">
            cited
          </Chip>
        )}
        <span className={styles.spacer} />
        <span className={cx(styles.score, 'mono')}>{score === null ? '—' : formatFixed(score, 3)}</span>
        <ChevronDown className={cx(styles.chevron, expanded && styles.chevronOpen)} aria-hidden="true" />
      </button>
      <span className={styles.scoreTrack} aria-hidden="true">
        <span className={styles.scoreBar} style={{ width: score !== null && maxScore > 0 ? pct(score / maxScore) : '0%' }} />
      </span>
      <div className={cx(styles.chunkText, expanded && styles.chunkTextOpen)}>
        {chunk === undefined ? (
          loading ? (
            <Skeleton lines={2} />
          ) : null
        ) : chunk === null ? (
          <span className="muted">Not in the knowledge base.</span>
        ) : (
          <>
            {chunk.source && <span className={styles.chunkSource}>{chunk.source}</span>}
            <p>{chunk.text}</p>
          </>
        )}
      </div>
    </li>
  );
}

// ---- Routing --------------------------------------------------------------------------------

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className={styles.kvRow}>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function yesNo(value: boolean): ReactNode {
  return value ? (
    <Chip size="sm" tone="warn">
      yes
    </Chip>
  ) : (
    <span className="muted">no</span>
  );
}

function Routing({ turn, trace }: { turn: ThreadTurn; trace: Trace }) {
  const route = lastSpan(trace, 'route');
  const llms = spansOf(trace, 'llm');
  const guards = spansOf(trace, 'guard');
  const decided = turnRoute(turn);
  const answeredBy = text(lastSpan(trace, 'llm')?.attributes.model);
  const cascaded = llms.some((s) => s.attributes.cascaded === true);
  const regenerated = llms.some((s) => s.attributes.regenerated === true);
  const versions: Array<{ stage: string; version: string }> = [];
  for (const s of trace.spans) {
    if (s.model_version && !versions.some((v) => v.stage === s.stage && v.version === s.model_version)) versions.push({ stage: s.stage, version: s.model_version });
  }

  return (
    <dl className={styles.kv}>
      <Row label="Route">
        {decided ? (
          <>
            <Chip size="sm" tone={ROUTE_TONES[decided]} dot>
              {ROUTE_LABELS[decided]}
            </Chip>
            {answeredBy && <span className={styles.kvNote}>answered by the {answeredBy} model</span>}
          </>
        ) : (
          <span className="muted">No router on this system{llms.length ? '; the dialogue model answered directly' : ''}.</span>
        )}
      </Row>
      {route && (
        <>
          <Row label="Reason">
            <span className={styles.reason}>{text(route.attributes.reason) ?? '—'}</span>
          </Row>
          <Row label="Router">
            <span className="mono">{text(route.attributes.router) ?? '—'}</span>
          </Row>
          <Row label="Intent">{text(route.attributes.intent) ?? '—'}</Row>
          <Row label="Sentiment">
            <Sentiment value={route.attributes.sentiment} />
          </Row>
        </>
      )}
      <Row label="Guard">{guards.length === 0 ? <span className="muted">No guard on this system.</span> : guards.map((g, i) => <GuardResult key={i} span={g} pass={i} total={guards.length} />)}</Row>
      <Row label="Schema">{llms.length === 0 ? <span className="muted">—</span> : llms.map((s, i) => <SchemaResult key={i} span={s} pass={i} total={llms.length} />)}</Row>
      <Row label="Cascaded">{yesNo(cascaded)}</Row>
      <Row label="Regenerated">{yesNo(regenerated)}</Row>
      <Row label="Models">
        {versions.length === 0 ? (
          <span className="muted">No model versions in the trace.</span>
        ) : (
          <ul className={styles.versions}>
            {versions.map((v) => (
              <li key={`${v.stage}:${v.version}`}>
                <span className={styles.versionStage}>{stageLabel(v.stage)}</span>
                <span className={cx(styles.versionValue, 'mono')} title={v.version}>
                  {v.version}
                </span>
              </li>
            ))}
          </ul>
        )}
      </Row>
    </dl>
  );
}

function Sentiment({ value }: { value: unknown }) {
  const n = typeof value === 'number' ? value : Number.parseFloat(String(value ?? ''));
  if (!Number.isFinite(n)) return <span className="muted">—</span>;
  const clamped = Math.max(-1, Math.min(1, n));
  return (
    <span className={styles.sentiment} title="Caller sentiment, −1 to 1">
      <span className="mono">{formatFixed(n, 2)}</span>
      <span className={styles.sentimentTrack} aria-hidden="true">
        <span className={styles.sentimentMarker} style={{ left: pct((clamped + 1) / 2) }} />
      </span>
      <span className={styles.kvNote}>{n > 0.2 ? 'positive' : n < -0.2 ? 'negative' : 'neutral'}</span>
    </span>
  );
}

function passLabel(pass: number, total: number): string | null {
  if (total < 2) return null;
  return pass === 0 ? 'first' : 'after regeneration';
}

function GuardResult({ span, pass, total }: { span: StageSpan; pass: number; total: number }) {
  const kinds = attrList(span, 'violations').map(String).filter(Boolean);
  const label = passLabel(pass, total);
  return (
    <span className={styles.guardPass}>
      {label && <span className={styles.passLabel}>{label}</span>}
      {kinds.length === 0 ? (
        <Chip size="sm" tone="ok">
          clean
        </Chip>
      ) : (
        kinds.map((kind, i) => (
          <Chip key={`${kind}-${i}`} size="sm" tone="danger" mono>
            {kind}
          </Chip>
        ))
      )}
    </span>
  );
}

function SchemaResult({ span, pass, total }: { span: StageSpan; pass: number; total: number }) {
  const valid = span.attributes.schema_valid;
  const error = text(span.attributes.schema_error);
  const label = passLabel(pass, total);
  return (
    <span className={styles.guardPass}>
      {label && <span className={styles.passLabel}>{label}</span>}
      {valid === true ? (
        <Chip size="sm" tone="ok">
          valid
        </Chip>
      ) : valid === false ? (
        <Chip size="sm" tone="danger">
          invalid
        </Chip>
      ) : (
        <span className="muted">—</span>
      )}
      {error && <span className={styles.schemaError}>{error}</span>}
    </span>
  );
}

// ---- Raw ------------------------------------------------------------------------------------

function RawJson({ trace }: { trace: Trace }) {
  const json = useMemo(() => JSON.stringify(trace, null, 2), [trace]);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(timer);
  }, [copied]);

  return (
    <div className={styles.raw}>
      <IconButton
        size="sm"
        label={copied ? 'Copied' : 'Copy JSON'}
        className={styles.copy}
        onClick={() => {
          void copyText(json).then((ok) => setCopied(ok));
        }}
      >
        {copied ? <Check /> : <Copy />}
      </IconButton>
      <pre className={cx(styles.json, 'mono')} tabIndex={0}>
        {json}
      </pre>
    </div>
  );
}
