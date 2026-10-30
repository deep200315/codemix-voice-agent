/** The live page's call state: turns built from socket events as they arrive, the session id,
 * notices for errors that belong to no turn, and the selection the inspector follows. Drives
 * the shared `VoiceSocket`: connects on mount, sends `start` whenever the session or the
 * system changes, closes on unmount. Capture is the composer's job (`useRecorder`); this hook
 * forwards frames and turns the assembled reply into a WAV blob for the thread. Playing the
 * reply as it streams is `useReplyPlayback`'s job; here the first frame only moves the turn to
 * `speaking`.
 *
 * Events are matched to turns in order: the server answers one turn at a time per connection,
 * so every event belongs to the oldest turn still waiting. The status walks
 * `transcribing -> thinking` (transcript) `-> synthesizing` (reply) `-> speaking` (first audio
 * frame) `-> done` (latency). */

import { useCallback, useEffect, useReducer, useRef, useSyncExternalStore } from 'react';

import type { AgentReply, Trace, Transcript } from '@/lib/api';
import { encodeWav, type Recording } from '@/lib/audio';
import { newLocalId, newSessionId } from '@/lib/ids';
import type { SocketState, VoiceSocket } from '@/lib/socket';

import { errorTitle, isPending, type ThreadTurn, type TurnError } from './turn';

/** A row in the thread that is not a turn: a server error with nothing in flight, a dropped
 * frame. Cleared by New call or dismissed one by one. */
export interface ThreadNotice {
  id: string;
  at: number;
  tone: 'danger' | 'warn' | 'info';
  title: string;
  detail?: string;
  code?: string | null;
}

/** No event for this long on an in-flight turn fails it. Generous because the first turn on a
 * cold system also loads its models. */
export const TURN_TIMEOUT_MS = 180_000;

interface CallState {
  sessionId: string;
  turns: ThreadTurn[];
  notices: ThreadNotice[];
  /** The user's pick for the inspector; `null` follows the newest turn. */
  selectedId: string | null;
}

type CallAction =
  | { type: 'new_call'; sessionId: string }
  | { type: 'add_turn'; turn: Omit<ThreadTurn, 'index'> }
  | { type: 'transcript'; transcript: Transcript | null }
  | { type: 'reply'; reply: AgentReply }
  /** The first binary frame of the reply arrived (a no-op for the frames after it). */
  | { type: 'audio_frame' }
  | { type: 'audio'; audio: Blob }
  | { type: 'latency'; trace: Trace }
  | { type: 'error'; error: TurnError; at: number; noticeId: string }
  | { type: 'connection_lost'; willReconnect: boolean }
  | { type: 'notice'; notice: ThreadNotice }
  | { type: 'dismiss_notice'; id: string }
  | { type: 'select'; id: string | null };

/** Applies `patch` to the oldest turn still waiting on the server; `null` when there is none. */
function patchPending(state: CallState, patch: (turn: ThreadTurn) => ThreadTurn): CallState | null {
  const i = state.turns.findIndex(isPending);
  const current = i >= 0 ? state.turns[i] : undefined;
  if (!current) return null;
  const turns = state.turns.slice();
  turns[i] = patch(current);
  return { ...state, turns };
}

function reduce(state: CallState, action: CallAction): CallState {
  switch (action.type) {
    case 'new_call':
      return { sessionId: action.sessionId, turns: [], notices: [], selectedId: null };
    case 'add_turn': {
      const turn: ThreadTurn = { ...action.turn, index: state.turns.length + 1 };
      return { ...state, turns: [...state.turns, turn], selectedId: null };
    }
    case 'transcript':
      return patchPending(state, (t) => ({ ...t, transcript: action.transcript, status: 'thinking' })) ?? state;
    case 'reply':
      return patchPending(state, (t) => ({ ...t, reply: action.reply, status: 'synthesizing' })) ?? state;
    case 'audio_frame': {
      // Idempotent: the same state back after the first frame, so the 70-odd frames of a long
      // reply do not re-render the thread.
      const pending = state.turns.find(isPending);
      if (!pending || pending.status === 'speaking') return state;
      return patchPending(state, (t) => ({ ...t, status: 'speaking' })) ?? state;
    }
    case 'audio':
      return patchPending(state, (t) => ({ ...t, replyAudio: action.audio })) ?? state;
    case 'latency':
      return patchPending(state, (t) => ({ ...t, trace: action.trace, status: 'done' })) ?? state;
    case 'error': {
      const next = patchPending(state, (t) => ({ ...t, error: action.error, status: 'error' }));
      if (next) return next;
      // Nothing in flight: the error is about the call (unknown_config, bad_message), not a turn.
      const notice: ThreadNotice = {
        id: action.noticeId,
        at: action.at,
        tone: 'danger',
        title: errorTitle(action.error),
        detail: action.error.message,
        code: action.error.code,
      };
      return { ...state, notices: [...state.notices, notice] };
    }
    case 'connection_lost': {
      const message = action.willReconnect
        ? 'The connection dropped while the agent was answering. Reconnecting; send the turn again.'
        : 'The connection closed before the agent answered.';
      return patchPending(state, (t) => ({ ...t, error: { code: null, message }, status: 'error' })) ?? state;
    }
    case 'notice':
      return { ...state, notices: [...state.notices.filter((n) => n.id !== action.notice.id), action.notice] };
    case 'dismiss_notice':
      return { ...state, notices: state.notices.filter((n) => n.id !== action.id) };
    case 'select':
      return state.selectedId === action.id ? state : { ...state, selectedId: action.id };
  }
}

export interface LiveCall {
  sessionId: string;
  turns: ThreadTurn[];
  notices: ThreadNotice[];
  /** The turn the inspector shows: the user's pick, else the newest. */
  selectedTurn: ThreadTurn | null;
  /** The turn waiting on the server, if any. */
  pendingTurn: ThreadTurn | null;
  socketState: SocketState;
  connected: boolean;
  select: (id: string | null) => void;
  dismissNotice: (id: string) => void;
  /** A fresh session id and an empty thread; `start` goes out with the next render. */
  newCall: () => void;
  /** Re-sends `start` for the current call, which also clears audio the server buffered for a
   * recording the caller cancelled. */
  restart: () => void;
  /** A typed turn. `false` when the socket is not open (nothing is added to the thread). */
  sendText: (text: string) => boolean;
  /** Caller audio while recording; dropped when the socket is not open. */
  sendAudioFrame: (pcm16: Int16Array) => void;
  /** The recording just finished: adds the turn and sends `end_of_utterance`. */
  sendSpoken: (recording: Recording) => boolean;
}

export function useLiveCall(socket: VoiceSocket, config: string | undefined): LiveCall {
  const [state, dispatch] = useReducer(reduce, undefined, () => ({ sessionId: newSessionId(), turns: [], notices: [], selectedId: null }));
  const socketState = useSyncExternalStore(socket.subscribe, () => socket.state, () => 'closed' as const);
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const disarm = useCallback(() => {
    if (timeoutRef.current !== null) {
      clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }
  }, []);

  // Every event on an in-flight turn pushes the deadline back; `latency` or `error` ends it.
  const arm = useCallback(() => {
    disarm();
    timeoutRef.current = setTimeout(() => {
      timeoutRef.current = null;
      dispatch({
        type: 'error',
        error: { code: null, message: `No answer from the server after ${Math.round(TURN_TIMEOUT_MS / 60_000)} minutes.` },
        at: Date.now(),
        noticeId: newLocalId('notice'),
      });
    }, TURN_TIMEOUT_MS);
  }, [disarm]);

  // Server events -> turn state. Declared before the connect effect so its cleanup runs first:
  // the `close` our own `socket.close()` emits on unmount must not read as a dropped line.
  useEffect(() => {
    const offs = [
      socket.on('transcript', (transcript) => {
        dispatch({ type: 'transcript', transcript });
        arm();
      }),
      socket.on('reply', (reply) => {
        dispatch({ type: 'reply', reply });
        arm();
      }),
      socket.on('audio_frame', () => {
        dispatch({ type: 'audio_frame' });
        arm();
      }),
      socket.on('audio', ({ pcm16, sampleRate }) => {
        if (pcm16.length) dispatch({ type: 'audio', audio: encodeWav(pcm16, sampleRate) });
        arm();
      }),
      socket.on('latency', (trace) => {
        dispatch({ type: 'latency', trace });
        disarm();
      }),
      socket.on('error', (event) => {
        dispatch({ type: 'error', error: { code: event.code, message: event.message }, at: Date.now(), noticeId: newLocalId('notice') });
        disarm();
      }),
      socket.on('protocol_error', (err) => {
        dispatch({ type: 'notice', notice: { id: 'protocol', at: Date.now(), tone: 'warn', title: 'Dropped a frame the console did not understand', detail: err.message } });
      }),
      socket.on('close', ({ willReconnect }) => {
        dispatch({ type: 'connection_lost', willReconnect });
        disarm();
      }),
    ];
    return () => {
      for (const off of offs) off();
      disarm();
    };
  }, [socket, arm, disarm]);

  // The connection lives with the page.
  useEffect(() => {
    socket.connect();
    return () => socket.close();
  }, [socket]);

  // `start` names the call and the system; the socket keeps it and re-sends it after a reconnect.
  useEffect(() => {
    if (config) socket.start({ sessionId: state.sessionId, config });
  }, [socket, state.sessionId, config]);

  const sendText = useCallback(
    (text: string): boolean => {
      const trimmed = text.trim();
      if (!trimmed || !socket.sendText(trimmed)) return false;
      dispatch({ type: 'add_turn', turn: { id: newLocalId('turn'), at: Date.now(), kind: 'typed', text: trimmed, status: 'thinking' } });
      arm();
      return true;
    },
    [socket, arm],
  );

  const sendSpoken = useCallback(
    (recording: Recording): boolean => {
      if (recording.pcm16.length === 0 || !socket.endOfUtterance()) return false;
      dispatch({
        type: 'add_turn',
        turn: {
          id: newLocalId('turn'),
          at: Date.now(),
          kind: 'spoken',
          callerAudio: encodeWav(recording.pcm16, recording.sampleRate),
          callerDurationMs: recording.durationMs,
          status: 'transcribing',
        },
      });
      arm();
      return true;
    },
    [socket, arm],
  );

  const sendAudioFrame = useCallback(
    (pcm16: Int16Array) => {
      socket.sendAudioFrame(pcm16);
    },
    [socket],
  );

  const newCall = useCallback(() => {
    disarm();
    dispatch({ type: 'new_call', sessionId: newSessionId() });
  }, [disarm]);

  const restart = useCallback(() => {
    if (config) socket.start({ sessionId: state.sessionId, config });
  }, [socket, config, state.sessionId]);

  const select = useCallback((id: string | null) => dispatch({ type: 'select', id }), []);
  const dismissNotice = useCallback((id: string) => dispatch({ type: 'dismiss_notice', id }), []);

  const pendingTurn = state.turns.find(isPending) ?? null;
  const picked = state.selectedId ? state.turns.find((t) => t.id === state.selectedId) : undefined;
  const selectedTurn = picked ?? state.turns[state.turns.length - 1] ?? null;

  return {
    sessionId: state.sessionId,
    turns: state.turns,
    notices: state.notices,
    selectedTurn,
    pendingTurn,
    socketState,
    connected: socketState === 'open',
    select,
    dismissNotice,
    newCall,
    restart,
    sendText,
    sendAudioFrame,
    sendSpoken,
  };
}
