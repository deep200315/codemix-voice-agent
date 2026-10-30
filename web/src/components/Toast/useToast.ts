import { useContext } from 'react';

import { type ToastApi, ToastContext } from './context';

/** `const { toast, error } = useToast();` – requires `ToastProvider` above (App.tsx mounts it). */
export function useToast(): ToastApi {
  const api = useContext(ToastContext);
  if (!api) throw new Error('useToast must be used inside <ToastProvider>');
  return api;
}
