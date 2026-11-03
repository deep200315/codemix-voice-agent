/** The console's HTTP client: every route of `codemix serve` (src/codemix/apps/server/API.md)
 * as a typed function, plus TypeScript mirrors of the domain models the server sends.
 *
 * This is the only module that knows URLs. Paths are relative, so the same build works behind
 * the Vite dev proxy and when `codemix serve` serves `web/dist` itself. Every function takes an
 * optional `{ signal }` so a page can cancel on unmount, and throws `ApiError` on a non-2xx
 * response (with the server's `detail` when it sent one). */

// ---- enums (codemix.domain.enums) ----------------------------------------------------------

export type Lang = 'hi-en' | 'te-en' | 'ta-en';
export type Emotion = 'neutral' | 'empathetic' | 'cheerful' | 'firm' | 'apologetic';
export type Action = 'continue' | 'escalate_human' | 'schedule_callback' | 'end_call';
export type Route = 'small' | 'large' | 'human' | 'clarify';
export type StageName = 'vad' | 'lid' | 'asr' | 'rag' | 'route' | 'llm' | 'guard' | 'tts';
export type ViolationKind =
  | 'threat'
  | 'legal_claim'
  | 'pii_echo'
  | 'off_policy_promise'
  | 'degenerate';

export const LANGS: readonly Lang[] = ['hi-en', 'te-en', 'ta-en'];
export const EMOTIONS: readonly Emotion[] = ['neutral', 'empathetic', 'cheerful', 'firm', 'apologetic'];
export const ACTIONS: readonly Action[] = ['continue', 'escalate_human', 'schedule_callback', 'end_call'];
export const ROUTES: readonly Route[] = ['small', 'large', 'human', 'clarify'];
export const STAGES: readonly StageName[] = ['vad', 'lid', 'asr', 'rag', 'route', 'llm', 'guard', 'tts'];

// ---- domain models ------------------------------------------------------------------------

/** `codemix.domain.transcript.Transcript`. `audio_ms` is 0 and `confidence` 1 for typed turns. */
export interface Transcript {
  text: string;
  /** ASR confidence in [0, 1]. */
  confidence: number;
  /** Length of the caller audio in milliseconds. */
  audio_ms: number;
  lang_tags: Lang[];
}

/** `codemix.domain.reply.AgentReply`: what the dialogue LLM returned. */
export interface AgentReply {
  text: string;
  emotion: Emotion;
  action: Action;
  /** KB chunk ids (`<source>#<n>`), resolvable with `getChunks`. */
  citations: string[];
}

export type AttrValue = string | number | boolean;

/** `codemix.domain.trace.StageSpan`. `attributes` carries the stage's explanation (API.md
 * "Turns over the WebSocket"): rag `chunk_ids`/`scores`, route `route`/`reason`/`router`/
 * `intent`/`sentiment`, llm `schema_valid`/`schema_error`/`cascaded`/`regenerated`, guard
 * `violations`/`n_violations`, lid `lang`. Lists arrive JSON-encoded as strings. */
export interface StageSpan {
  stage: StageName;
  ms: number;
  /** The stage paid first-call costs (warm-up, lazy loads). */
  cold: boolean;
  model_version: string | null;
  attributes: Record<string, AttrValue>;
}

/** `codemix.domain.trace.Trace`; `total_ms` is a computed field the server serializes. */
export interface Trace {
  trace_id: string;
  spans: StageSpan[];
  total_ms: number;
}

/** `codemix.domain.traffic.TurnFlags`. */
export interface TurnFlags {
  low_confidence: boolean;
  guard_triggered: boolean;
  handoff: boolean;
}

/** `codemix.domain.traffic.TrafficRecord`: one logged turn. Audio is by reference only; fetch
 * clips with `callAudioUrl` / `fetchCallAudio`. */
export interface TrafficRecord {
  session_id: string;
  /** ISO 8601 timestamp (UTC). */
  ts: string;
  config_name: string;
  /** Short hash of the per-stage model versions; "" in old logs. */
  config_version: string;
  trace_id: string;
  lang: Lang | null;
  /** `null` when VAD found no speech. */
  transcript: Transcript | null;
  reply: AgentReply;
  stage_ms: Partial<Record<StageName, number>>;
  cold: boolean;
  route: Route | null;
  flags: TurnFlags;
  /** Path relative to the log dir, e.g. `audio/<session>/<trace>-caller.wav`; `null` if not kept. */
  audio_ref: string | null;
  reply_audio_ref: string | null;
  /** `null` in logs written before traces were kept. */
  trace: Trace | null;
}

/** One row of `GET /v1/calls`. */
export interface CallSummary {
  session_id: string;
  config_name: string;
  started_at: string;
  last_at: string;
  turns: number;
  /** The last turn's language. */
  lang: Lang | null;
  /** Sum of the turns' latencies. */
  total_ms: number;
  routes: Partial<Record<Route, number>>;
  flags: Record<keyof TurnFlags, number>;
  /** The first transcript, for the list. */
  first_caller_text: string;
}

export interface CallDetail {
  session_id: string;
  /** In log order (oldest first). */
  turns: TrafficRecord[];
}

/** One entry of `GET /v1/configs`. */
export interface ConfigInfo {
  name: string;
  /** One sentence for the UI; may be empty or null for configs without one. */
  description: string | null;
  scenario: string;
  /** The scenario persona's name (e.g. Priya, Asha); null if the pack does not load. */
  agent?: string | null;
  /** The pipeline (and its models) is built and resident. */
  loaded: boolean;
  /** Stage name -> model version string (`"mlx_whisper:..."`). */
  stages: Record<string, string>;
}

export interface ConfigListing {
  default: string;
  configs: ConfigInfo[];
}

/** `codemix.domain.retrieval.Chunk`. `score` is set by the retriever (`q=`), `null` in listings. */
export interface Chunk {
  id: string;
  text: string;
  source: string;
  score: number | null;
}

export interface KbListing {
  scenario: string;
  chunks: Chunk[];
}

export type ResultKind =
  | 'asr'
  | 'rag'
  | 'dialogue'
  | 'routing'
  | 'latency'
  | 'agent'
  | 'drift'
  | 'shadow'
  | 'synth'
  | 'train';

export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

/** One entry of `GET /v1/results`: the newest `results/<date>/<name>.json`. `data` is the file as
 * is; the evals page knows the shapes per `kind` and falls back to a key/value view. */
export interface ResultEntry {
  name: string;
  /** `YYYY-MM-DD`. */
  date: string;
  /** The name's first `_`-separated token; a string so new kinds do not break the type. */
  kind: ResultKind | (string & {});
  path: string;
  data: JsonValue;
}

export interface Health {
  status: 'ok';
}

// ---- fetch wrapper -------------------------------------------------------------------------

export interface RequestOptions {
  signal?: AbortSignal;
}

/** A non-2xx response (or a body that is not the JSON we asked for). `detail` is the server's
 * `{"detail": ...}` message when present, otherwise the status text. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly url: string;

  constructor(status: number, detail: string, url: string) {
    super(status ? `${status} ${detail}` : detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.url = url;
  }
}

/** `true` for the error `fetch` itself throws when the server is unreachable. */
export function isNetworkError(err: unknown): boolean {
  return err instanceof TypeError;
}

/** Base path prefix; empty because the console is served from the same origin as the API. */
export const API_BASE = '';

/** `?a=1&b=x` from an options object; undefined and empty values are left out. */
function query(params: object): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (typeof value === 'number' || (typeof value === 'string' && value !== '')) search.set(key, String(value));
  }
  const s = search.toString();
  return s ? `?${s}` : '';
}

async function readDetail(res: Response): Promise<string> {
  const text = await res.text().catch(() => '');
  if (!text) return res.statusText || `HTTP ${res.status}`;
  try {
    const body: unknown = JSON.parse(text);
    if (body && typeof body === 'object' && 'detail' in body) {
      const detail = (body as { detail: unknown }).detail;
      return typeof detail === 'string' ? detail : JSON.stringify(detail);
    }
  } catch {
    // not JSON: fall through to the raw text
  }
  return text.slice(0, 500);
}

async function request<T>(path: string, init: RequestInit & RequestOptions = {}): Promise<T> {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    ...init,
    headers: { Accept: 'application/json', ...(init.body ? { 'Content-Type': 'application/json' } : {}), ...init.headers },
  });
  if (!res.ok) throw new ApiError(res.status, await readDetail(res), url);
  try {
    return (await res.json()) as T;
  } catch {
    throw new ApiError(res.status, 'response was not JSON', url);
  }
}

// ---- routes --------------------------------------------------------------------------------

/** `GET /healthz`. */
export function getHealth(opts?: RequestOptions): Promise<Health> {
  return request<Health>('/healthz', opts);
}

/** `GET /v1/configs`: the selectable systems; `default` is the server's. */
export function listConfigs(opts?: RequestOptions): Promise<ConfigListing> {
  return request<ConfigListing>('/v1/configs', opts);
}

export interface ListCallsParams {
  /** Newest `limit` calls (server default 50). */
  limit?: number;
  /** Only calls on this config. */
  config?: string;
}

/** `GET /v1/calls`, newest first. */
export async function listCalls(params: ListCallsParams = {}, opts?: RequestOptions): Promise<CallSummary[]> {
  const body = await request<{ calls: CallSummary[] }>(`/v1/calls${query(params)}`, opts);
  return body.calls;
}

/** `GET /v1/calls/{session_id}`; 404 -> `ApiError` with status 404. */
export function getCall(sessionId: string, opts?: RequestOptions): Promise<CallDetail> {
  return request<CallDetail>(`/v1/calls/${encodeURIComponent(sessionId)}`, opts);
}

export type ClipSide = 'caller' | 'agent';

/** URL of a stored clip, for `<audio src>` / `AudioPlayer`. 404 if the clip was not kept. */
export function callAudioUrl(sessionId: string, traceId: string, side: ClipSide): string {
  return `${API_BASE}/v1/calls/${encodeURIComponent(sessionId)}/audio/${encodeURIComponent(traceId)}/${side}`;
}

/** The clip as a WAV `Blob` (for waveforms and downloads). */
export async function fetchCallAudio(
  sessionId: string,
  traceId: string,
  side: ClipSide,
  opts?: RequestOptions,
): Promise<Blob> {
  const url = callAudioUrl(sessionId, traceId, side);
  const res = await fetch(url, { signal: opts?.signal, headers: { Accept: 'audio/wav' } });
  if (!res.ok) throw new ApiError(res.status, await readDetail(res), url);
  return res.blob();
}

export interface KbParams {
  /** Defaults to the server's default config. */
  config?: string;
}

/** `GET /v1/kb?config=`: every chunk of the config's scenario, in KB order (`score` null). */
export function listKb(params: KbParams = {}, opts?: RequestOptions): Promise<KbListing> {
  return request<KbListing>(`/v1/kb${query(params)}`, opts);
}

export interface SearchKbParams extends KbParams {
  /** Top-k (server default 6). */
  k?: number;
}

/** `GET /v1/kb?q=`: the config's retriever's top-k for `q`, with scores. */
export function searchKb(q: string, params: SearchKbParams = {}, opts?: RequestOptions): Promise<KbListing> {
  return request<KbListing>(`/v1/kb${query({ ...params, q })}`, opts);
}

/** `GET /v1/kb?ids=`: just those chunks (citation popovers); unknown ids are skipped. */
export async function getChunks(ids: readonly string[], params: KbParams = {}, opts?: RequestOptions): Promise<Chunk[]> {
  if (ids.length === 0) return [];
  const body = await request<KbListing>(`/v1/kb${query({ ...params, ids: ids.join(',') })}`, opts);
  return body.chunks;
}

/** `GET /v1/results`: one entry per result name, newest date wins. */
export async function listResults(opts?: RequestOptions): Promise<ResultEntry[]> {
  const body = await request<{ results: ResultEntry[] }>('/v1/results', opts);
  return body.results;
}

/** The voice WebSocket URL for this origin (`ws://host/v1/ws`, `wss:` under https). */
export function wsUrl(): string {
  const { protocol, host } = window.location;
  return `${protocol === 'https:' ? 'wss:' : 'ws:'}//${host}${API_BASE}/v1/ws`;
}

// ---- helpers over the models ---------------------------------------------------------------

/** The span of one stage, if the trace has it. */
export function spanOf(trace: Trace | null | undefined, stage: StageName): StageSpan | undefined {
  return trace?.spans.find((s) => s.stage === stage);
}

/** Turn latency: the trace total when present, else the summed `stage_ms`. */
export function turnLatencyMs(turn: Pick<TrafficRecord, 'trace' | 'stage_ms'>): number {
  if (turn.trace) return turn.trace.total_ms;
  let total = 0;
  for (const ms of Object.values(turn.stage_ms)) total += ms ?? 0;
  return total;
}

/** A span attribute that the server JSON-encoded as a string list (`chunk_ids`, `scores`,
 * `violations`), parsed; a plain string becomes a one-item list, missing -> []. */
export function attrList(span: StageSpan | undefined, key: string): AttrValue[] {
  const raw = span?.attributes[key];
  if (raw === undefined) return [];
  if (typeof raw !== 'string') return [raw];
  const text = raw.trim();
  if (text.startsWith('[')) {
    try {
      const parsed: unknown = JSON.parse(text);
      if (Array.isArray(parsed)) return parsed.filter((v): v is AttrValue => ['string', 'number', 'boolean'].includes(typeof v));
    } catch {
      // not JSON: treat as comma separated
    }
  }
  return text ? text.split(',').map((s) => s.trim()).filter(Boolean) : [];
}
