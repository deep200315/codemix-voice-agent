import { createContext, type ReactNode } from 'react';

export type ToastTone = 'neutral' | 'ok' | 'warn' | 'danger' | 'info';

export interface ToastOptions {
  title: ReactNode;
  description?: ReactNode;
  tone?: ToastTone;
  /** Auto-dismiss after this many ms (default 5000; 0 keeps it until dismissed). */
  durationMs?: number;
  /** One action button. */
  action?: { label: string; onClick: () => void };
  /** Replaces an existing toast with the same id instead of stacking. */
  id?: string;
}

export interface ToastRecord extends Required<Pick<ToastOptions, 'id' | 'tone' | 'durationMs'>> {
  title: ReactNode;
  description?: ReactNode;
  action?: ToastOptions['action'];
}

export interface ToastApi {
  /** Shows a toast and returns its id. */
  toast: (opts: ToastOptions) => string;
  /** Shorthand for a danger toast; `err` can be an `Error`, an `ApiError` or a string. */
  error: (title: ReactNode, err?: unknown) => string;
  dismiss: (id: string) => void;
  dismissAll: () => void;
}

export const ToastContext = createContext<ToastApi | null>(null);
