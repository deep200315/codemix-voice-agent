/** The thread's plain data model: one caller turn with everything the server sent back for it.
 * The live page builds these from socket events as they arrive; the Calls detail page builds
 * them from logged `TrafficRecord`s with `turnFromRecord`. `CallThread` and `TurnInspector`
 * read only this shape, so both pages render a call the same way. */

import {
  type AgentReply,
  callAudioUrl,
  type Lang,
  LANGS,
  type Route,
  ROUTES,
  type StageName,
  type StageSpan,
  type Trace,
  type TrafficRecord,
  type Transcript,
} from '@/lib/api';

/** Where a turn is in the pipeline, as the composer's status line walks it: `transcribing`
 * (spoken turns, until the `transcript` event), `thinking` (until `reply`), `synthesizing` (the
 * reply text is in and shown; until the first audio frame), `speaking` (from the first frame
 * until `latency`), then `done`; `error` when the server answered with one or the connection
 * died. The server streams the reply a sentence at a time, so `speaking` begins seconds before
 * the audio is complete and playback can outlast `done`. */
export type TurnStatus = 'transcribing' | 'thinking' | 'synthesizing' | 'speaking' | 'done' | 'error';

export interface TurnError {
  /** PROTOCOL.md error code (`no_audio`, `pipeline_error`...); `null` for client-side failures. */
  code: string | null;
  message: string;
}

export interface ThreadTurn {
  /** Stable key: a local id on the live page, the trace id for logged turns. */
  id: string;
  /** 1-based position in the call. */
  index: number;
  /** Epoch ms when the caller turn was sent (logged turns: the record's `ts`). */
  at: number;
  /** `spoken` turns carry a caller clip and go through VAD / ASR; `typed` ones skip both. */
  kind: 'spoken' | 'typed';
  /** The typed text, shown until the transcript echoes it. */
  text?: string;
  /** The caller's clip: a WAV `Blob` recorded locally, or a URL from `callAudioUrl`. */
  callerAudio?: Blob | string | null;
  /** Recorded length, used before the transcript (which carries `audio_ms`) arrives. */
  callerDurationMs?: number;
  /** `undefined` until the `transcript` event; `null` when VAD found no speech. */
  transcript?: Transcript | null;
  reply?: AgentReply;
  /** The spoken reply: a WAV `Blob` assembled from the frames, or a URL. */
  replyAudio?: Blob | string | null;
  /** `undefined` until the `latency` event; `null` for logs written without traces. */
  trace?: Trace | null;
  status: TurnStatus;
  error?: TurnError;
}

/** ASR confidence under this is flagged (server `DEFAULT_TAU`). */
export const LOW_CONFIDENCE = 0.5;

/** Still waiting on the server. */
export function isPending(turn: ThreadTurn): boolean {
  return turn.status !== 'done' && turn.status !== 'error';
}

/** What the caller said: the transcript when it is in, else the typed text. */
export function callerText(turn: ThreadTurn): string | null {
  if (turn.transcript?.text) return turn.transcript.text;
  return turn.text ?? null;
}

/** Every span of one stage, in order (the LLM and guard stages can run twice on a turn). */
export function spansOf(trace: Trace | null | undefined, stage: StageName): StageSpan[] {
  return trace ? trace.spans.filter((s) => s.stage === stage) : [];
}

/** The last span of a stage: the one that produced the reply when a stage ran twice. */
export function lastSpan(trace: Trace | null | undefined, stage: StageName): StageSpan | undefined {
  const spans = spansOf(trace, stage);
  return spans[spans.length - 1];
}

/** The turn's language: the LID span's `lang`, else the transcript's last tag. */
export function turnLang(turn: ThreadTurn): Lang | null {
  const lang = lastSpan(turn.trace, 'lid')?.attributes.lang;
  if (typeof lang === 'string' && (LANGS as readonly string[]).includes(lang)) return lang as Lang;
  const tags = turn.transcript?.lang_tags ?? [];
  return tags[tags.length - 1] ?? null;
}

/** The router's decision for the turn, from the route span. */
export function turnRoute(turn: ThreadTurn): Route | null {
  const route = lastSpan(turn.trace, 'route')?.attributes.route;
  return typeof route === 'string' && (ROUTES as readonly string[]).includes(route) ? (route as Route) : null;
}

/** When the first reply audio left the TTS stage, in ms from that stage's start: the
 * `first_audio_ms` attribute the server puts on the TTS span when it streams sentence by
 * sentence (the span's `ms` is the whole synthesis). `null` when the trace does not carry it. */
export function firstAudioMs(trace: Trace | null | undefined): number | null {
  const value = lastSpan(trace, 'tts')?.attributes.first_audio_ms;
  const n = typeof value === 'number' ? value : typeof value === 'string' ? Number.parseFloat(value) : Number.NaN;
  return Number.isFinite(n) && n >= 0 ? n : null;
}

/** Ms from the start of the turn to the first reply audio: everything before the TTS span plus
 * its `first_audio_ms`. `null` when the trace has no first-audio mark. */
export function firstAudioFromTurnStartMs(trace: Trace | null | undefined): number | null {
  const first = firstAudioMs(trace);
  if (first === null || !trace) return null;
  const tts = trace.spans.map((s) => s.stage).lastIndexOf('tts');
  let before = 0;
  for (const span of trace.spans.slice(0, tts)) before += span.ms;
  return before + first;
}

/** Caller audio length in ms: the transcript's `audio_ms` once known, else the recorded length. */
export function callerAudioMs(turn: ThreadTurn): number | null {
  if (turn.transcript && turn.transcript.audio_ms > 0) return turn.transcript.audio_ms;
  return turn.callerDurationMs ?? null;
}

/** One line per error code for toasts and the inline row (PROTOCOL.md "Errors"). */
export const ERROR_TITLES: Record<string, string> = {
  bad_message: 'The server rejected the message',
  unknown_config: 'Unknown system',
  no_audio: 'No audio reached the server',
  bad_audio: 'The audio was not 16-bit PCM',
  utterance_too_long: 'The utterance was longer than 30 s',
  pipeline_error: 'The pipeline failed',
};

export function errorTitle(error: TurnError): string {
  return (error.code && ERROR_TITLES[error.code]) || (error.code ? 'The server reported an error' : 'Connection problem');
}

/** A logged turn (`GET /v1/calls/{id}`) as the thread renders it: clips become URLs, the
 * status is `done`, and `kind` follows whether a caller clip was kept. */
export function turnFromRecord(record: TrafficRecord, index: number): ThreadTurn {
  const spoken = record.audio_ref !== null || (record.transcript?.audio_ms ?? 0) > 0;
  const at = Date.parse(record.ts);
  return {
    id: record.trace_id,
    index,
    at: Number.isNaN(at) ? 0 : at,
    kind: spoken ? 'spoken' : 'typed',
    text: spoken ? undefined : record.transcript?.text,
    callerAudio: record.audio_ref ? callAudioUrl(record.session_id, record.trace_id, 'caller') : null,
    callerDurationMs: record.transcript?.audio_ms,
    transcript: record.transcript,
    reply: record.reply,
    replyAudio: record.reply_audio_ref ? callAudioUrl(record.session_id, record.trace_id, 'agent') : null,
    trace: record.trace,
    status: 'done',
  };
}
