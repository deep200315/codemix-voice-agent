import { Component, type ErrorInfo, type ReactNode } from 'react';

import { Card } from '@/components/Card/Card';
import { Chip } from '@/components/Chip/Chip';
import { EmptyState } from '@/components/EmptyState/EmptyState';
import type { ResultEntry } from '@/lib/api';
import { formatDate } from '@/lib/format';

import styles from './EvalsPage.module.css';
import { latestDate, resultDate } from './results';

export interface EvalSectionProps {
  /** Anchor id, also the nav link target (`asr`, `agent`). */
  id: string;
  title: string;
  /** One line under the title: the headline story when there is data. */
  subtitle?: ReactNode;
  /** The entries of this kind; an empty list renders the empty state with `command`. */
  entries: readonly ResultEntry[];
  /** The CLI that produces this result, shown when there is none yet. */
  command: string;
  /** What the section shows, for the empty state. */
  description: string;
  actions?: ReactNode;
  children?: ReactNode;
}

/** One evaluation section: a card with a serif title, run count and date chips, and its content
 * behind an error boundary so a surprising file never takes the page down. */
export function EvalSection({ id, title, subtitle, entries, command, description, actions, children }: EvalSectionProps) {
  const latest = latestDate(entries);
  const n = entries.length;
  return (
    <Card
      as="section"
      id={id}
      serifTitle
      title={title}
      subtitle={subtitle}
      className={styles.section}
      actions={
        <>
          {actions}
          {n > 0 && (
            <Chip size="sm" mono title={`${n} result ${n === 1 ? 'file' : 'files'}`}>
              {n} {n === 1 ? 'run' : 'runs'}
            </Chip>
          )}
          {latest && (
            <Chip size="sm" title={`Newest result: ${latest}`}>
              {formatDate(resultDate(latest))}
            </Chip>
          )}
        </>
      }
    >
      {n === 0 ? (
        <EmptyState
          size="sm"
          title={`No ${title.toLowerCase()} results yet`}
          body={
            <>
              {description} Run <code className={styles.code}>{command}</code> to produce one.
            </>
          }
        />
      ) : (
        <SectionErrorBoundary name={title}>
          <div className={styles.body}>{children}</div>
        </SectionErrorBoundary>
      )}
    </Card>
  );
}

interface BoundaryProps {
  name: string;
  children: ReactNode;
}

interface BoundaryState {
  error: Error | null;
}

/** Catches a render error inside one section; the other sections keep working. */
export class SectionErrorBoundary extends Component<BoundaryProps, BoundaryState> {
  override state: BoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): BoundaryState {
    return { error };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`Evaluations: the ${this.props.name} section failed to render`, error, info.componentStack);
  }

  override render(): ReactNode {
    if (this.state.error) {
      return (
        <EmptyState
          size="sm"
          tone="danger"
          title={`${this.props.name} could not be rendered`}
          body={<span className="mono">{this.state.error.message || 'Unexpected result shape.'}</span>}
        />
      );
    }
    return this.props.children;
  }
}
