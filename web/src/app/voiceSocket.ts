/** The one `VoiceSocket` the app shares: the live page drives it, the sidebar's status pill
 * watches its state. It is created lazily and not connected until a page calls `connect()`. */

import { useSyncExternalStore } from 'react';

import { type SocketState, VoiceSocket } from '@/lib/socket';

let shared: VoiceSocket | null = null;

export function getVoiceSocket(): VoiceSocket {
  if (!shared) shared = new VoiceSocket();
  return shared;
}

/** Replaces the shared instance (tests). */
export function setVoiceSocket(socket: VoiceSocket | null): void {
  shared = socket;
}

function subscribe(fn: () => void): () => void {
  return getVoiceSocket().subscribe(fn);
}

function getState(): SocketState {
  return getVoiceSocket().state;
}

/** The shared socket's state, re-rendering on change. */
export function useSocketState(): SocketState {
  return useSyncExternalStore(subscribe, getState, () => 'closed' as const);
}
