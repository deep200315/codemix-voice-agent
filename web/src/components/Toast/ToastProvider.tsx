import { CircleAlert, CircleCheck, Info, TriangleAlert, X } from 'lucide-react';
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { cx } from '@/lib/cx';
import { newLocalId } from '@/lib/ids';

import { type ToastApi, ToastContext, type ToastOptions, type ToastRecord, type ToastTone } from './context';
import styles from './Toast.module.css';

const MAX_VISIBLE = 5;

const ICONS: Record<ToastTone, ReactNode> = {
  neutral: <Info />,
  info: <Info />,
  ok: <CircleCheck />,
  warn: <TriangleAlert />,
  danger: <CircleAlert />,
};

function describeError(err: unknown): string | undefined {
  if (!err) return undefined;
  if (typeof err === 'string') return err;
  if (err instanceof Error) return 'detail' in err && typeof err.detail === 'string' ? err.detail : err.message;
  return String(err);
}

/** Mounts the toast region (top right, `aria-live="polite"`) and provides `useToast`. */
export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ToastRecord[]>([]);
  const timers = useRef(new Map<string, ReturnType<typeof setTimeout>>());

  const dismiss = useCallback((id: string) => {
    const timer = timers.current.get(id);
    if (timer) clearTimeout(timer);
    timers.current.delete(id);
    setToasts((list) => list.filter((t) => t.id !== id));
  }, []);

  const toast = useCallback(
    (opts: ToastOptions): string => {
      const id = opts.id ?? newLocalId('toast');
      const record: ToastRecord = {
        id,
        title: opts.title,
        description: opts.description,
        tone: opts.tone ?? 'neutral',
        durationMs: opts.durationMs ?? 5000,
        action: opts.action,
      };
      setToasts((list) => {
        const rest = list.filter((t) => t.id !== id);
        return [...rest, record].slice(-MAX_VISIBLE);
      });
      const existing = timers.current.get(id);
      if (existing) clearTimeout(existing);
      if (record.durationMs > 0) {
        timers.current.set(
          id,
          setTimeout(() => dismiss(id), record.durationMs),
        );
      }
      return id;
    },
    [dismiss],
  );

  const api = useMemo<ToastApi>(
    () => ({
      toast,
      error: (title, err) => toast({ title, description: describeError(err), tone: 'danger', durationMs: 8000 }),
      dismiss,
      dismissAll: () => {
        for (const timer of timers.current.values()) clearTimeout(timer);
        timers.current.clear();
        setToasts([]);
      },
    }),
    [toast, dismiss],
  );

  useEffect(() => {
    const pending = timers.current;
    return () => {
      for (const timer of pending.values()) clearTimeout(timer);
      pending.clear();
    };
  }, []);

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div className={styles.region} aria-live="polite" aria-relevant="additions" role="status">
        {toasts.map((t) => (
          <div key={t.id} className={cx(styles.toast, styles[t.tone])} role={t.tone === 'danger' ? 'alert' : undefined}>
            <span className={styles.icon} aria-hidden="true">
              {ICONS[t.tone]}
            </span>
            <div className={styles.body}>
              <div className={styles.title}>{t.title}</div>
              {t.description !== undefined && <div className={styles.description}>{t.description}</div>}
              {t.action && (
                <button
                  type="button"
                  className={styles.action}
                  onClick={() => {
                    t.action?.onClick();
                    dismiss(t.id);
                  }}
                >
                  {t.action.label}
                </button>
              )}
            </div>
            <button type="button" className={styles.close} aria-label="Dismiss" onClick={() => dismiss(t.id)}>
              <X size={14} />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}
