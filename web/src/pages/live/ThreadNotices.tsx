import { CircleAlert, Info, Loader2, TriangleAlert, X } from 'lucide-react';

import { Chip } from '@/components/Chip/Chip';
import { IconButton } from '@/components/IconButton/IconButton';
import { cx } from '@/lib/cx';

import styles from './ThreadNotices.module.css';
import type { ThreadNotice } from './useLiveCall';

export interface ThreadNoticesProps {
  notices: readonly ThreadNotice[];
  onDismiss: (id: string) => void;
  /** The socket is backing off; shows the reconnect row. */
  reconnecting: boolean;
}

/** Rows after the turns: errors that belong to no turn (unknown system, a rejected message),
 * dropped frames, and the reconnect row while the socket backs off. */
export function ThreadNotices({ notices, onDismiss, reconnecting }: ThreadNoticesProps) {
  if (notices.length === 0 && !reconnecting) return null;
  return (
    <div className={styles.root}>
      {notices.map((n) => (
        <div key={n.id} className={cx(styles.notice, styles[n.tone])} role={n.tone === 'danger' ? 'alert' : 'status'}>
          <span className={styles.icon} aria-hidden="true">
            {n.tone === 'danger' ? <CircleAlert /> : n.tone === 'warn' ? <TriangleAlert /> : <Info />}
          </span>
          <div className={styles.body}>
            <div className={styles.title}>
              {n.title}
              {n.code && (
                <Chip size="sm" mono tone={n.tone === 'danger' ? 'danger' : 'warn'}>
                  {n.code}
                </Chip>
              )}
            </div>
            {n.detail && <p className={styles.detail}>{n.detail}</p>}
          </div>
          <IconButton size="sm" label="Dismiss" onClick={() => onDismiss(n.id)}>
            <X />
          </IconButton>
        </div>
      ))}
      {reconnecting && (
        <div className={cx(styles.notice, styles.warn)} role="status">
          <span className={cx(styles.icon, styles.spin)} aria-hidden="true">
            <Loader2 />
          </span>
          <div className={styles.body}>
            <div className={styles.title}>Reconnecting to the server</div>
            <p className={styles.detail}>The call resumes under the same id as soon as the connection is back.</p>
          </div>
        </div>
      )}
    </div>
  );
}
