import { useState } from 'react';

import { Tabs } from '@/components';
import { CallThread, type ThreadTurn, TurnInspector } from '@/pages/live';

import styles from './CallTranscript.module.css';
import { useMediaQuery } from './useMediaQuery';

type View = 'thread' | 'inspector';

export interface CallTranscriptProps {
  turns: readonly ThreadTurn[];
  /** The inspected turn; the newest when `null` or unknown. */
  selectedId: string | null;
  onSelect: (id: string) => void;
  /** The call's system, for citation lookups in the thread and the inspector. */
  config?: string;
}

/** The live page's thread and inspector, read-only, side by side on wide screens and as two
 * tabs under 1000px (where the live page also folds the inspector into a tab). */
export function CallTranscript({ turns, selectedId, onSelect, config }: CallTranscriptProps) {
  const narrow = useMediaQuery('(max-width: 999px)');
  const [view, setView] = useState<View>('thread');
  const selected = turns.find((t) => t.id === selectedId) ?? turns[turns.length - 1];
  if (!selected) return null;

  const showThread = !narrow || view === 'thread';
  const showInspector = !narrow || view === 'inspector';

  return (
    <div className={styles.root}>
      {narrow && (
        <Tabs<View>
          variant="pill"
          size="sm"
          stretch
          aria-label="Call views"
          value={view}
          onChange={setView}
          tabs={[
            { id: 'thread', label: 'Thread', count: turns.length },
            {
              id: 'inspector',
              label: (
                <>
                  Inspector <span className={styles.tabTurn}>#{selected.index}</span>
                </>
              ),
            },
          ]}
        />
      )}
      <div className={styles.columns}>
        {showThread && (
          <div className={styles.thread}>
            <CallThread turns={turns} selectedId={selected.id} onSelect={onSelect} config={config} pinToNewest={false} />
          </div>
        )}
        {showInspector && (
          <aside className={styles.inspector} aria-label={`Turn ${selected.index} inspector`}>
            <TurnInspector turn={selected} turnCount={turns.length} config={config} className={styles.inspectorFrame} />
          </aside>
        )}
      </div>
    </div>
  );
}
