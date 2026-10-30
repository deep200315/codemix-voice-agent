import { FlaskConical, RefreshCw } from 'lucide-react';
import { useEffect, useState } from 'react';

import { PageHeader } from '@/app/PageHeader';
import { Button } from '@/components/Button/Button';
import { Card } from '@/components/Card/Card';
import { Chip } from '@/components/Chip/Chip';
import { EmptyState } from '@/components/EmptyState/EmptyState';
import { Skeleton } from '@/components/Skeleton/Skeleton';
import { useToast } from '@/components/Toast/useToast';
import { listResults, type ResultEntry } from '@/lib/api';
import { cx } from '@/lib/cx';
import { formatDate, formatNumber } from '@/lib/format';

import styles from './EvalsPage.module.css';
import { groupByKind, latestDate, resultDate } from './results';
import { AgentSection } from './sections/AgentSection';
import { AsrSection } from './sections/AsrSection';
import { DialogueSection } from './sections/DialogueSection';
import { DriftSection } from './sections/DriftSection';
import { LatencySection } from './sections/LatencySection';
import { OtherSection } from './sections/OtherSection';
import { RetrievalSection } from './sections/RetrievalSection';
import { RoutingSection } from './sections/RoutingSection';
import { ShadowSection } from './sections/ShadowSection';
import { SynthSection } from './sections/SynthSection';
import { TrainSection } from './sections/TrainSection';

interface SectionDef {
  /** The anchor the section renders with and the nav links to. */
  id: string;
  /** `ResultEntry.kind` it consumes. */
  kind: string;
  title: string;
  Section: (props: { entries: readonly ResultEntry[] }) => JSX.Element;
}

/** DESIGN.md order, then the two kinds the results folder also holds. */
const SECTIONS: readonly SectionDef[] = [
  { id: 'asr', kind: 'asr', title: 'ASR', Section: AsrSection },
  { id: 'retrieval', kind: 'rag', title: 'Retrieval', Section: RetrievalSection },
  { id: 'dialogue', kind: 'dialogue', title: 'Dialogue LLM', Section: DialogueSection },
  { id: 'routing', kind: 'routing', title: 'Routing', Section: RoutingSection },
  { id: 'agent', kind: 'agent', title: 'Agent evals', Section: AgentSection },
  { id: 'latency', kind: 'latency', title: 'Latency', Section: LatencySection },
  { id: 'drift', kind: 'drift', title: 'Drift', Section: DriftSection },
  { id: 'shadow', kind: 'shadow', title: 'Shadow', Section: ShadowSection },
  { id: 'data', kind: 'synth', title: 'Data', Section: SynthSection },
  { id: 'training', kind: 'train', title: 'Training', Section: TrainSection },
];

const KNOWN_KINDS = new Set(SECTIONS.map((s) => s.kind));

interface LoadState {
  status: 'loading' | 'ready' | 'error';
  entries: ResultEntry[];
  error?: unknown;
}

function describe(err: unknown): string {
  if (err instanceof Error) return 'detail' in err && typeof err.detail === 'string' ? err.detail : err.message;
  return 'The server did not answer.';
}

/** `/evals`: every eval result the server has, one section per kind (web/DESIGN.md "Evaluations"). */
export function EvalsPage() {
  const { error: toastError } = useToast();
  const [state, setState] = useState<LoadState>({ status: 'loading', entries: [] });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    listResults({ signal: controller.signal }).then(
      (entries) => setState({ status: 'ready', entries }),
      (err: unknown) => {
        if (controller.signal.aborted) return;
        setState((s) => ({ status: 'error', entries: s.entries, error: err }));
        toastError('Could not load results', err);
      },
    );
    return () => controller.abort();
  }, [attempt, toastError]);

  const reload = () => {
    setState((s) => ({ ...s, status: 'loading' }));
    setAttempt((n) => n + 1);
  };

  const { status, entries } = state;
  const byKind = groupByKind(entries);
  const latest = latestDate(entries);
  const other = entries.filter((e) => !KNOWN_KINDS.has(e.kind));
  const refreshing = status === 'loading' && entries.length > 0;
  const initialLoading = status === 'loading' && entries.length === 0;

  return (
    <div className={styles.page}>
      <PageHeader
        title="Evaluations"
        subtitle="Every eval the pipeline has run, from the newest result file of each name."
        meta={
          status === 'ready' || refreshing ? (
            <>
              <Chip size="sm" mono>
                {formatNumber(entries.length, 0)} {entries.length === 1 ? 'result' : 'results'}
              </Chip>
              {latest && (
                <Chip size="sm" title={`Newest result file: ${latest}`}>
                  updated {formatDate(resultDate(latest))}
                </Chip>
              )}
            </>
          ) : undefined
        }
        actions={
          <Button icon={<RefreshCw />} onClick={reload} loading={refreshing} disabled={initialLoading}>
            Refresh
          </Button>
        }
      />

      {initialLoading && <LoadingSections />}

      {status === 'error' && entries.length === 0 && (
        <EmptyState
          size="lg"
          tone="danger"
          icon={<FlaskConical />}
          title="Could not load results"
          body={<span className="mono">{describe(state.error)}</span>}
          actions={
            <Button variant="primary" onClick={reload}>
              Retry
            </Button>
          }
        />
      )}

      {status !== 'error' && !initialLoading && entries.length === 0 && (
        <EmptyState
          size="lg"
          icon={<FlaskConical />}
          title="No evaluations yet"
          body={
            <>
              <code className={styles.code}>codemix serve</code> lists every <code className={styles.code}>results/&lt;date&gt;/&lt;name&gt;.json</code>. Run an eval such as{' '}
              <code className={styles.code}>codemix eval-asr</code>, <code className={styles.code}>codemix eval-rag</code> or <code className={styles.code}>codemix eval-agent</code> and refresh.
            </>
          }
          actions={<Button onClick={reload}>Refresh</Button>}
        />
      )}

      {entries.length > 0 && (
        <>
          <nav aria-label="Sections" className={styles.nav}>
            {SECTIONS.map((s) => {
              const count = byKind.get(s.kind)?.length ?? 0;
              return (
                <a key={s.id} href={`#${s.id}`} className={cx(styles.navLink, count === 0 && styles.navEmpty)}>
                  {s.title}
                  <span className={styles.navCount} aria-label={`${count} ${count === 1 ? 'result' : 'results'}`}>
                    {count}
                  </span>
                </a>
              );
            })}
            {other.length > 0 && (
              <a href="#other" className={styles.navLink}>
                Other
                <span className={styles.navCount}>{other.length}</span>
              </a>
            )}
          </nav>

          <div className={styles.sections} aria-busy={refreshing || undefined} style={refreshing ? { opacity: 0.6, transition: 'opacity var(--motion)' } : undefined}>
            {SECTIONS.map(({ id, kind, Section }) => (
              <Section key={id} entries={byKind.get(kind) ?? []} />
            ))}
            <OtherSection entries={other} />
          </div>
        </>
      )}
    </div>
  );
}

function LoadingSections() {
  return (
    <div className={styles.skeletons} aria-busy="true" aria-label="Loading evaluations">
      {[0, 1, 2].map((i) => (
        <Card key={i}>
          <div className={styles.skeletonBody}>
            <Skeleton width={i === 1 ? 160 : 120} height={26} />
            <Skeleton width="60%" />
            <div className={styles.skeletonTiles}>
              {[0, 1, 2, 3].map((j) => (
                <Skeleton key={j} height={92} radius={14} />
              ))}
            </div>
            <Skeleton height={i === 2 ? 160 : 220} radius={10} />
          </div>
        </Card>
      ))}
    </div>
  );
}
