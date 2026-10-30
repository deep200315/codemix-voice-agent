import { useEffect, useState } from 'react';

import { getHealth } from '@/lib/api';
import type { SocketState } from '@/lib/socket';

import { useSocketState } from './voiceSocket';

export type HealthState = 'unknown' | 'ok' | 'down';

/** What the status pill shows. `connected` when the socket is open or, with no socket, when
 * `/healthz` answers; `reconnecting` while the socket backs off; `offline` when the server
 * does not answer; `checking` before the first probe. */
export type ServerStatus = 'connected' | 'reconnecting' | 'offline' | 'checking';

export interface ServerStatusInfo {
  status: ServerStatus;
  health: HealthState;
  socket: SocketState;
  /** `Date.now()` of the last `/healthz` probe. */
  checkedAt: number | null;
}

export const HEALTH_INTERVAL_MS = 10_000;

export function deriveStatus(health: HealthState, socket: SocketState): ServerStatus {
  if (socket === 'connecting' || socket === 'reconnecting') return 'reconnecting';
  if (socket === 'open') return 'connected';
  if (health === 'ok') return 'connected';
  if (health === 'down') return 'offline';
  return 'checking';
}

/** Polls `/healthz` every `intervalMs` (paused while the tab is hidden) and combines it with
 * the shared socket's state. */
export function useServerStatus(intervalMs: number = HEALTH_INTERVAL_MS): ServerStatusInfo {
  const socket = useSocketState();
  const [probe, setProbe] = useState<{ health: HealthState; checkedAt: number | null }>({ health: 'unknown', checkedAt: null });

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let controller: AbortController | null = null;

    const tick = async () => {
      if (cancelled) return;
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
        timer = setTimeout(tick, intervalMs);
        return;
      }
      controller = new AbortController();
      let health: HealthState;
      try {
        const res = await getHealth({ signal: controller.signal });
        health = res.status === 'ok' ? 'ok' : 'down';
      } catch (err) {
        if (cancelled || (err instanceof DOMException && err.name === 'AbortError')) return;
        health = 'down';
      }
      if (cancelled) return;
      setProbe({ health, checkedAt: Date.now() });
      timer = setTimeout(tick, intervalMs);
    };

    const onVisible = () => {
      if (document.visibilityState === 'visible') {
        if (timer) clearTimeout(timer);
        void tick();
      }
    };

    void tick();
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      controller?.abort();
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [intervalMs]);

  return { status: deriveStatus(probe.health, socket), health: probe.health, socket, checkedAt: probe.checkedAt };
}
