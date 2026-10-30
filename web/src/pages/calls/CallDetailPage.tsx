import { Copy, Download, RefreshCw } from 'lucide-react';
import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';

import { PageHeader } from '@/app/PageHeader';
import { Button, Card, Chip, EmptyState, IconButton, Skeleton, useToast } from '@/components';
import { ApiError, type CallDetail, getCall, ROUTES } from '@/lib/api';
import { LANG_LABELS, ROUTE_LABELS, ROUTE_TONES, TOTAL_BUDGET_MS } from '@/lib/colors';
import { cx } from '@/lib/cx';
import { formatDateTime, formatMs, formatNumber, formatTime, pluralize } from '@/lib/format';
import { shortId } from '@/lib/ids';

import { type CallFacts, summarizeCall } from './callModel';
import styles from './CallDetailPage.module.css';
import { CallTranscript } from './CallTranscript';
import { copyText } from '@/lib/clipboard';
import { describeError } from './describeError';
import { FlagChips } from './FlagChips';
import { toThreadTurns } from './threadTurns';
import { useRequest } from './useRequest';

/** `6 turns · Oct 30, 14:05 · 4 min 12 s`, the one-line summary under the title. */
function describeCall(facts: CallFacts): string {
  if (!facts.startedAt) return 'This call has no turns in the log yet.';
  const parts = [pluralize(facts.turns, 'turn'), formatDateTime(facts.startedAt)];
  if (facts.durationMs > 0) parts.push(formatMs(facts.durationMs));
  return parts.join(' · ');
}

function Fact({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className={styles.fact}>
      <dt className="eyebrow">{label}</dt>
      <dd className={styles.factValue}>{children}</dd>
      {hint !== undefined && <dd className={styles.factHint}>{hint}</dd>}
    </div>
  );
}

/** The counts the list already folds per call, laid out as label / value pairs. */
function CallFactsGrid({ facts }: { facts: CallFacts }) {
  const overBudget = facts.avgMs > TOTAL_BUDGET_MS;
  const turnKinds = [
    facts.spoken ? `${formatNumber(facts.spoken, 0)} spoken` : '',
    facts.typed ? `${formatNumber(facts.typed, 0)} typed` : '',
    facts.silent ? `${formatNumber(facts.silent, 0)} no speech` : '',
  ].filter(Boolean);
  const routes = ROUTES.filter((r) => (facts.routes[r] ?? 0) > 0);
  return (
    <Card as="section" padding="sm" aria-label="Call summary">
      <dl className={styles.factGrid}>
        <Fact label="Started" hint={facts.endedAt && facts.durationMs > 0 ? `ended ${formatTime(facts.endedAt, true)} · ${formatMs(facts.durationMs)}` : 'a single turn'}>
          {facts.startedAt ? formatDateTime(facts.startedAt) : '—'}
        </Fact>
        <Fact label="Latency" hint={`${formatMs(facts.avgMs)} / turn · max ${formatMs(facts.maxMs)} · budget ${formatMs(TOTAL_BUDGET_MS)}`}>
          <span className={cx('tabular', overBudget && styles.over)}>{formatMs(facts.totalMs)}</span>
        </Fact>
        <Fact label="Turns" hint={turnKinds.join(' · ') || undefined}>
          <span className="tabular">{formatNumber(facts.turns, 0)}</span>
        </Fact>
        <Fact label="Routes">
          {routes.length ? (
            routes.map((r) => (
              <Chip key={r} size="sm" tone={ROUTE_TONES[r]} dot>
                {ROUTE_LABELS[r]}
                {(facts.routes[r] ?? 0) > 1 && <span className={styles.chipCount}>×{facts.routes[r]}</span>}
              </Chip>
            ))
          ) : (
            <span className={styles.faint}>—</span>
          )}
        </Fact>
        <Fact label="Flags">
          <FlagChips flags={facts.flags} />
        </Fact>
        <Fact label="Models" hint={facts.coldTurns ? `${pluralize(facts.coldTurns, 'turn')} paid cold-start costs` : 'no cold starts'}>
          {facts.configVersions.length ? (
            facts.configVersions.map((v) => (
              <Chip key={v} size="sm" mono title="Hash of the per-stage model versions">
                {v}
              </Chip>
            ))
          ) : (
            <span className={styles.faint}>—</span>
          )}
        </Fact>
      </dl>
    </Card>
  );
}

function FactsSkeleton() {
  return (
    <Card as="section" padding="sm" aria-label="Call summary" aria-busy="true">
      <dl className={styles.factGrid}>
        {['Started', 'Latency', 'Turns', 'Routes', 'Flags', 'Models'].map((label) => (
          <div key={label} className={styles.fact}>
            <dt className="eyebrow">{label}</dt>
            <dd className={styles.factValue}>
              <Skeleton width="60%" height={16} />
            </dd>
          </div>
        ))}
      </dl>
    </Card>
  );
}

/** Message-shaped placeholders while the log loads. */
function TranscriptSkeleton() {
  return (
    <div className={styles.loading} aria-busy="true" aria-label="Loading the call">
      <div className={styles.loadingThread}>
        {[72, 88, 60, 92].map((width, i) => (
          <div key={i} className={cx(styles.bubble, i % 2 ? styles.bubbleAgent : styles.bubbleCaller)} style={{ width: `${width}%` }}>
            <Skeleton width={56} height={10} />
            <Skeleton lines={i % 2 ? 3 : 2} />
          </div>
        ))}
      </div>
      <div className={styles.loadingInspector}>
        <Skeleton height={32} />
        <Skeleton lines={6} />
      </div>
    </div>
  );
}

/** `/calls/:id`: one logged call, read-only. The header folds the records into the same counts the
 * list shows; the thread and the inspector are the live page's components fed from the log. */
export function CallDetailPage() {
  const { id = '' } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { toast, error: toastError } = useToast();

  const load = useCallback((signal: AbortSignal) => getCall(id, { signal }), [id]);
  const call = useRequest(load);
  // `useRequest` keeps the previous call's turns while a new id loads; only show this id's.
  const detail: CallDetail | undefined = call.stale ? undefined : call.data;
  const turns = useMemo(() => (detail ? toThreadTurns(detail) : []), [detail]);
  const facts = useMemo(() => (detail ? summarizeCall(detail) : null), [detail]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const notFound = call.error instanceof ApiError && call.error.status === 404;

  // A toast for real failures; an unknown id is a state of the page, not an error.
  useEffect(() => {
    if (call.error !== undefined && !(call.error instanceof ApiError && call.error.status === 404)) toastError('Could not load the call', call.error);
  }, [call.error, toastError]);

  const copyId = async () => {
    if (await copyText(id)) toast({ title: 'Call id copied', description: <span className="mono">{id}</span>, tone: 'ok', durationMs: 2500 });
    else toastError('Could not copy the call id', 'The browser refused clipboard access.');
  };

  // The records as the server sent them, for sharing a call or replaying it offline.
  const exportJson = () => {
    if (!detail) return;
    const blob = new Blob([JSON.stringify(detail, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `call-${shortId(id, 12)}.json`;
    document.body.append(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  let subtitle: string;
  if (facts) subtitle = describeCall(facts);
  else if (call.loading) subtitle = 'Loading the call log…';
  else if (notFound) subtitle = 'This id is not in the turn log.';
  else subtitle = 'The call could not be loaded.';

  let content: ReactNode;
  if (detail && facts) {
    content =
      turns.length === 0 ? (
        <EmptyState size="md" title="No turns logged" body="The server knows this call but has not written a turn for it yet." actions={<Button onClick={call.reload}>Refresh</Button>} />
      ) : (
        <CallTranscript turns={turns} selectedId={selectedId} onSelect={setSelectedId} />
      );
  } else if (call.loading) {
    content = <TranscriptSkeleton />;
  } else if (notFound) {
    content = (
      <EmptyState
        size="lg"
        title="No such call"
        body={
          <>
            No call with id <span className="mono">{id}</span> is in the turn log. It may have been served from another log directory, or the log was cleared.
          </>
        }
        actions={<Button variant="primary" onClick={() => navigate('/calls')}>Back to calls</Button>}
      />
    );
  } else {
    content = (
      <EmptyState
        size="lg"
        tone="danger"
        title="Could not load the call"
        body={describeError(call.error)}
        actions={
          <>
            <Button variant="primary" onClick={call.reload}>
              Retry
            </Button>
            <Button onClick={() => navigate('/calls')}>Back to calls</Button>
          </>
        }
      />
    );
  }

  return (
    <div className={styles.page}>
      <PageHeader
        title="Call"
        subtitle={subtitle}
        backTo={{ to: '/calls', label: 'Calls' }}
        meta={
          <>
            <Chip mono icon={<Copy />} onClick={() => void copyId()} title={`Copy ${id}`} aria-label={`Copy call id ${id}`}>
              {shortId(id, 12)}
            </Chip>
            {facts?.configName && <Chip mono>{facts.configName}</Chip>}
            {facts?.lang && <Chip tone="info">{LANG_LABELS[facts.lang]}</Chip>}
          </>
        }
        actions={
          <>
            <Button icon={<Download />} onClick={exportJson} disabled={!detail}>
              Export JSON
            </Button>
            <IconButton label="Refresh" variant="secondary" onClick={call.reload} disabled={call.loading}>
              <RefreshCw className={cx(call.loading && styles.spinning)} />
            </IconButton>
          </>
        }
      />
      {facts && facts.turns > 0 ? <CallFactsGrid facts={facts} /> : call.loading && <FactsSkeleton />}
      {content}
    </div>
  );
}
