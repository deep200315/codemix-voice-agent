/** Shapes of `results/<date>/<name>.json` as the evals page reads them (web/DESIGN.md
 * "Evaluations"). `GET /v1/results` sends every file as is (`ResultEntry.data`), so each kind
 * has a structural check here: an entry that does not match renders through the key/value
 * fallback instead of crashing its section. Field names mirror the Python report models; the
 * numbers the page does not strictly need are nullable so an older or trimmed file still parses. */

import type { JsonValue, ResultEntry } from '@/lib/api';

// ---- JSON helpers --------------------------------------------------------------------------

export type JsonObject = { [key: string]: JsonValue };

export function isRecord(v: unknown): v is JsonObject {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** A finite number or `null`. */
export function num(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function str(v: unknown): string | null {
  return typeof v === 'string' ? v : null;
}

function bool(v: unknown): boolean | null {
  return typeof v === 'boolean' ? v : null;
}

/** `v` as a string list; non-strings are dropped, a missing value is `[]`. */
function strList(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [];
}

function numList(v: unknown): number[] {
  return Array.isArray(v) ? v.filter((x): x is number => typeof x === 'number' && Number.isFinite(x)) : [];
}

/** Every entry of an object parsed with `parse`; entries that fail are skipped. */
function recordOf<T>(v: unknown, parse: (x: unknown) => T | null): Record<string, T> {
  const out: Record<string, T> = {};
  if (!isRecord(v)) return out;
  for (const [key, value] of Object.entries(v)) {
    const parsed = parse(value);
    if (parsed !== null) out[key] = parsed;
  }
  return out;
}

function listOf<T>(v: unknown, parse: (x: unknown) => T | null): T[] {
  if (!Array.isArray(v)) return [];
  const out: T[] = [];
  for (const item of v) {
    const parsed = parse(item);
    if (parsed !== null) out.push(parsed);
  }
  return out;
}

const numRecord = (v: unknown): Record<string, number> => recordOf(v, num);

// ---- shared pieces -------------------------------------------------------------------------

/** `codemix.evals.stage.latency` summary of one stage (and the dialogue eval's LLM timing). */
export interface LatencyStats {
  n: number;
  p50_ms: number;
  p95_ms: number;
  mean_ms: number | null;
  max_ms: number | null;
}

export function parseLatencyStats(v: unknown): LatencyStats | null {
  if (!isRecord(v)) return null;
  const p50 = num(v.p50_ms);
  const p95 = num(v.p95_ms);
  if (p50 === null || p95 === null) return null;
  return { n: num(v.n) ?? 0, p50_ms: p50, p95_ms: p95, mean_ms: num(v.mean_ms), max_ms: num(v.max_ms) };
}

// ---- ASR (`codemix eval-asr`) ---------------------------------------------------------------

export interface AsrErrors {
  hits: number;
  substitutions: number;
  deletions: number;
  insertions: number;
}

export interface AsrSlice {
  n_utterances: number;
  audio_s: number | null;
  wer: number;
  wer_scoring: number | null;
  cer: number | null;
  errors: AsrErrors | null;
}

export interface AsrResult {
  config_name: string;
  model: string;
  manifest: string | null;
  created_at: string | null;
  /** Real-time factor: compute seconds per audio second. */
  rtf: number | null;
  overall: AsrSlice;
  slices: Record<string, AsrSlice>;
  looping_clips: number | null;
  /** Share of the WER contributed by hallucination loops. */
  loop_insertion_share: number | null;
  wer_without_loops: number | null;
  wer_scoring_without_loops: number | null;
}

function parseAsrSlice(v: unknown): AsrSlice | null {
  if (!isRecord(v)) return null;
  const wer = num(v.wer);
  if (wer === null) return null;
  let errors: AsrErrors | null = null;
  if (isRecord(v.errors)) {
    const e = v.errors;
    errors = { hits: num(e.hits) ?? 0, substitutions: num(e.substitutions) ?? 0, deletions: num(e.deletions) ?? 0, insertions: num(e.insertions) ?? 0 };
  }
  return { n_utterances: num(v.n_utterances) ?? 0, audio_s: num(v.audio_s), wer, wer_scoring: num(v.wer_scoring), cer: num(v.cer), errors };
}

export function parseAsr(data: JsonValue): AsrResult | null {
  if (!isRecord(data)) return null;
  const config = str(data.config_name);
  const overall = parseAsrSlice(data.overall);
  if (config === null || overall === null) return null;
  return {
    config_name: config,
    model: str(data.model) ?? '',
    manifest: str(data.manifest),
    created_at: str(data.created_at),
    rtf: num(data.rtf),
    overall,
    slices: recordOf(data.slices, parseAsrSlice),
    looping_clips: num(data.looping_clips),
    loop_insertion_share: num(data.loop_insertion_share),
    wer_without_loops: num(data.wer_without_loops),
    wer_scoring_without_loops: num(data.wer_scoring_without_loops),
  };
}

// ---- Retrieval (`codemix eval-rag`) ---------------------------------------------------------

export interface RagSlice {
  n_queries: number;
  recall_at_k: number;
  hit_rate_at_k: number | null;
  mrr: number | null;
}

export interface RagQuery {
  id: string;
  mix: string | null;
  gold: string[];
  retrieved: string[];
  scores: number[];
  /** 1-based rank of the first gold chunk; `null` when none was retrieved. */
  rank: number | null;
}

export interface RagResult {
  scenario: string | null;
  retriever: string;
  queries: string | null;
  k: number | null;
  created_at: string | null;
  overall: RagSlice;
  slices: Record<string, RagSlice>;
  results: RagQuery[];
}

function parseRagSlice(v: unknown): RagSlice | null {
  if (!isRecord(v)) return null;
  const recall = num(v.recall_at_k);
  if (recall === null) return null;
  return { n_queries: num(v.n_queries) ?? 0, recall_at_k: recall, hit_rate_at_k: num(v.hit_rate_at_k), mrr: num(v.mrr) };
}

function parseRagQuery(v: unknown): RagQuery | null {
  if (!isRecord(v)) return null;
  const id = str(v.id);
  if (id === null) return null;
  return { id, mix: str(v.mix), gold: strList(v.gold), retrieved: strList(v.retrieved), scores: numList(v.scores), rank: num(v.rank) };
}

export function parseRag(data: JsonValue): RagResult | null {
  if (!isRecord(data)) return null;
  const retriever = str(data.retriever);
  const overall = parseRagSlice(data.overall);
  if (retriever === null || overall === null) return null;
  return {
    scenario: str(data.scenario),
    retriever,
    queries: str(data.queries),
    k: num(data.k),
    created_at: str(data.created_at),
    overall,
    slices: recordOf(data.slices, parseRagSlice),
    results: listOf(data.results, parseRagQuery),
  };
}

// ---- Dialogue LLM (`codemix eval-dialogue`) -------------------------------------------------

/** gold label -> predicted label -> count. */
export type Confusion = Record<string, Record<string, number>>;

export interface LabelAccuracy {
  n: number;
  accuracy: number;
  confusion: Confusion;
}

export interface CitationScores {
  precision: number | null;
  recall: number | null;
  recall_in_context: number | null;
}

export interface DialogueSlice {
  n_rows: number;
  /** Share of raw outputs that met the reply schema without repair. */
  schema_validity: number;
  emotion: LabelAccuracy | null;
  action: LabelAccuracy | null;
  /** Reply Indic share within 0.3 of the caller's. */
  language_match: number | null;
  n_language_scored: number | null;
  /** Pure-English replies to code-mixed callers. */
  pure_english_to_mixed: number | null;
  n_mixed_callers: number | null;
  policy_violation_rate: number | null;
  policy_violations: Record<string, number>;
  citations: CitationScores | null;
  mean_reply_words: number | null;
  gold_mean_reply_words: number | null;
  already_paid_firm: number | null;
  n_already_paid: number | null;
  llm_latency: LatencyStats | null;
}

export interface ReplyLike {
  text: string;
  emotion: string | null;
  action: string | null;
  citations: string[];
}

export interface DialogueExample {
  id: string;
  lang: string | null;
  situation: string | null;
  caller_text: string;
  gold: ReplyLike | null;
  pred: ReplyLike | null;
  schema_ok: boolean | null;
  parse_error: string | null;
  llm_ms: number | null;
}

export interface DialogueResult {
  config_name: string;
  model: string;
  adapter: string | null;
  rows_path: string | null;
  retriever: string | null;
  k: number | null;
  created_at: string | null;
  cold_llm_ms: number[];
  overall: DialogueSlice;
  by_lang: Record<string, DialogueSlice>;
  by_situation: Record<string, DialogueSlice>;
  examples: DialogueExample[];
}

function parseLabelAccuracy(v: unknown): LabelAccuracy | null {
  if (!isRecord(v)) return null;
  const accuracy = num(v.accuracy);
  if (accuracy === null) return null;
  return { n: num(v.n) ?? 0, accuracy, confusion: recordOf(v.confusion, numRecord) };
}

function parseDialogueSlice(v: unknown): DialogueSlice | null {
  if (!isRecord(v)) return null;
  const n = num(v.n_rows);
  const schema = num(v.schema_validity);
  if (n === null || schema === null) return null;
  const cites = isRecord(v.citations) ? v.citations : null;
  return {
    n_rows: n,
    schema_validity: schema,
    emotion: parseLabelAccuracy(v.emotion),
    action: parseLabelAccuracy(v.action),
    language_match: num(v.language_match),
    n_language_scored: num(v.n_language_scored),
    pure_english_to_mixed: num(v.pure_english_to_mixed),
    n_mixed_callers: num(v.n_mixed_callers),
    policy_violation_rate: num(v.policy_violation_rate),
    policy_violations: numRecord(v.policy_violations),
    citations: cites ? { precision: num(cites.precision), recall: num(cites.recall), recall_in_context: num(cites.recall_in_context) } : null,
    mean_reply_words: num(v.mean_reply_words),
    gold_mean_reply_words: num(v.gold_mean_reply_words),
    already_paid_firm: num(v.already_paid_firm),
    n_already_paid: num(v.n_already_paid),
    llm_latency: parseLatencyStats(v.llm_latency),
  };
}

function parseReply(v: unknown): ReplyLike | null {
  if (!isRecord(v)) return null;
  const text = str(v.text);
  if (text === null) return null;
  return { text, emotion: str(v.emotion), action: str(v.action), citations: strList(v.citations) };
}

function parseExample(v: unknown): DialogueExample | null {
  if (!isRecord(v)) return null;
  const id = str(v.id);
  const caller = str(v.caller_text);
  if (id === null || caller === null) return null;
  return {
    id,
    lang: str(v.lang),
    situation: str(v.situation),
    caller_text: caller,
    gold: parseReply(v.gold),
    pred: parseReply(v.pred),
    schema_ok: bool(v.schema_ok),
    parse_error: str(v.parse_error),
    llm_ms: num(v.llm_ms),
  };
}

export function parseDialogue(data: JsonValue): DialogueResult | null {
  if (!isRecord(data)) return null;
  const config = str(data.config_name);
  const overall = parseDialogueSlice(data.overall);
  if (config === null || overall === null) return null;
  return {
    config_name: config,
    model: str(data.model) ?? '',
    adapter: str(data.adapter),
    rows_path: str(data.rows_path),
    retriever: str(data.retriever),
    k: num(data.k),
    created_at: str(data.created_at),
    cold_llm_ms: numList(data.cold_llm_ms),
    overall,
    by_lang: recordOf(data.by_lang, parseDialogueSlice),
    by_situation: recordOf(data.by_situation, parseDialogueSlice),
    examples: listOf(data.examples, parseExample),
  };
}

// ---- Routing (`codemix eval-routing`) -------------------------------------------------------

export interface RoutingPolicy {
  policy: string;
  n_turns: number;
  n_llm_turns: number;
  n_large: number;
  n_human: number;
  n_clarify: number;
  large_ratio: number | null;
  /** Mean judge score of the chosen replies. */
  quality: number;
  /** Quality as a share of the always-large policy's. */
  quality_vs_large: number | null;
  /** Cost indexed to always-large = 1. */
  relative_cost: number;
  on_frontier: boolean;
  meets_target: boolean;
}

export interface RoutingResult {
  labels: string | null;
  created_at: string | null;
  split: string | null;
  n_rows: number | null;
  delta: number | null;
  max_large_ratio: number | null;
  large_cost: number | null;
  target_quality: number | null;
  target_large_ratio: number | null;
  policies: RoutingPolicy[];
}

function parsePolicy(v: unknown): RoutingPolicy | null {
  if (!isRecord(v)) return null;
  const policy = str(v.policy);
  const quality = num(v.quality);
  const cost = num(v.relative_cost);
  if (policy === null || quality === null || cost === null) return null;
  return {
    policy,
    n_turns: num(v.n_turns) ?? 0,
    n_llm_turns: num(v.n_llm_turns) ?? 0,
    n_large: num(v.n_large) ?? 0,
    n_human: num(v.n_human) ?? 0,
    n_clarify: num(v.n_clarify) ?? 0,
    large_ratio: num(v.large_ratio),
    quality,
    quality_vs_large: num(v.quality_vs_large),
    relative_cost: cost,
    on_frontier: bool(v.on_frontier) ?? false,
    meets_target: bool(v.meets_target) ?? false,
  };
}

export function parseRouting(data: JsonValue): RoutingResult | null {
  if (!isRecord(data)) return null;
  const policies = listOf(data.policies, parsePolicy);
  if (!Array.isArray(data.policies) || policies.length === 0) return null;
  return {
    labels: str(data.labels),
    created_at: str(data.created_at),
    split: str(data.split),
    n_rows: num(data.n_rows),
    delta: num(data.delta),
    max_large_ratio: num(data.max_large_ratio),
    large_cost: num(data.large_cost),
    target_quality: num(data.target_quality),
    target_large_ratio: num(data.target_large_ratio),
    policies,
  };
}

// ---- Latency (`codemix eval-latency`) -------------------------------------------------------

export interface LatencyStage {
  stage: string;
  /** First call in the process (model load, warm-up); `null` when it was not measured. */
  cold: LatencyStats | null;
  warm: LatencyStats | null;
  budget_ms: number | null;
  model_version: string | null;
}

export interface LatencyResult {
  config_name: string;
  created_at: string | null;
  n_runs: number | null;
  n_utterances: number | null;
  stages: LatencyStage[];
  total: LatencyStage | null;
}

function parseLatencyStage(v: unknown): LatencyStage | null {
  if (!isRecord(v)) return null;
  const stage = str(v.stage);
  if (stage === null) return null;
  return { stage, cold: parseLatencyStats(v.cold), warm: parseLatencyStats(v.warm), budget_ms: num(v.budget_ms), model_version: str(v.model_version) };
}

export function parseLatency(data: JsonValue): LatencyResult | null {
  if (!isRecord(data)) return null;
  const config = str(data.config_name);
  if (config === null || !Array.isArray(data.stages)) return null;
  return {
    config_name: config,
    created_at: str(data.created_at),
    n_runs: num(data.n_runs),
    n_utterances: num(data.n_utterances),
    stages: listOf(data.stages, parseLatencyStage),
    total: parseLatencyStage(data.total),
  };
}

// ---- Agent evals (`codemix eval-agent`) -----------------------------------------------------

export interface AgentCase {
  case_id: string;
  success: boolean;
  turns: number;
  failures: string[];
  scores: Record<string, number>;
  category: string;
  redteam: boolean;
  passed: Record<string, boolean>;
  warnings: string[];
  final_action: string | null;
  ended_by: string | null;
  simulator_resamples: number | null;
}

export interface AgentResult {
  suite: string;
  config_name: string;
  results: AgentCase[];
  mode: string | null;
  created_at: string | null;
  simulator_model: string | null;
  judge_model: string | null;
  judge_prompt_version: string | null;
  /** Judge agreement with hand labels; `null` until calibrated. */
  judge_kappa: number | null;
  /** Overall pass: success and action and compliance. */
  success_rate: number;
  pass_rates: Record<string, number>;
  mean_scores: Record<string, number>;
}

function parseAgentCase(v: unknown): AgentCase | null {
  if (!isRecord(v)) return null;
  const id = str(v.case_id);
  if (id === null) return null;
  return {
    case_id: id,
    success: bool(v.success) ?? false,
    turns: num(v.turns) ?? 0,
    failures: strList(v.failures),
    scores: numRecord(v.scores),
    category: str(v.category) ?? 'uncategorized',
    redteam: bool(v.redteam) ?? false,
    passed: recordOf(v.passed, bool),
    warnings: strList(v.warnings),
    final_action: str(v.final_action),
    ended_by: str(v.ended_by),
    simulator_resamples: num(v.simulator_resamples),
  };
}

export function parseAgent(data: JsonValue): AgentResult | null {
  if (!isRecord(data)) return null;
  const suite = str(data.suite);
  const config = str(data.config_name);
  const successRate = num(data.success_rate);
  if (suite === null || config === null || successRate === null || !isRecord(data.pass_rates)) return null;
  return {
    suite,
    config_name: config,
    results: listOf(data.results, parseAgentCase),
    mode: str(data.mode),
    created_at: str(data.created_at),
    simulator_model: str(data.simulator_model),
    judge_model: str(data.judge_model),
    judge_prompt_version: str(data.judge_prompt_version),
    judge_kappa: num(data.judge_kappa),
    success_rate: successRate,
    pass_rates: numRecord(data.pass_rates),
    mean_scores: numRecord(data.mean_scores),
  };
}

// ---- Drift (`codemix drift`) ----------------------------------------------------------------

export interface DriftStat {
  feature: string;
  /** `psi` or `mmd`. */
  statistic: string;
  value: number;
  p_value: number | null;
  n_reference: number | null;
  n_window: number | null;
}

export interface DriftAlert {
  feature: string;
  statistic: string;
  level: string;
  value: number | null;
  threshold: number | null;
  p_value: number | null;
  message: string;
}

export interface DriftResult {
  created_at: string | null;
  reference: string | null;
  window: string | null;
  n_turns: number | null;
  stats: DriftStat[];
  alerts: DriftAlert[];
  skipped: Record<string, JsonValue>;
  alerting: boolean;
}

function parseDriftStat(v: unknown): DriftStat | null {
  if (!isRecord(v)) return null;
  const feature = str(v.feature);
  const value = num(v.value);
  if (feature === null || value === null) return null;
  return { feature, statistic: str(v.statistic) ?? '', value, p_value: num(v.p_value), n_reference: num(v.n_reference), n_window: num(v.n_window) };
}

function parseDriftAlert(v: unknown): DriftAlert | null {
  if (!isRecord(v)) return null;
  const feature = str(v.feature);
  if (feature === null) return null;
  return {
    feature,
    statistic: str(v.statistic) ?? '',
    level: str(v.level) ?? 'alert',
    value: num(v.value),
    threshold: num(v.threshold),
    p_value: num(v.p_value),
    message: str(v.message) ?? '',
  };
}

export function parseDrift(data: JsonValue): DriftResult | null {
  if (!isRecord(data)) return null;
  const alerting = bool(data.alerting);
  if (alerting === null || !Array.isArray(data.stats)) return null;
  return {
    created_at: str(data.created_at),
    reference: str(data.reference),
    window: str(data.window),
    n_turns: num(data.n_turns),
    stats: listOf(data.stats, parseDriftStat),
    alerts: listOf(data.alerts, parseDriftAlert),
    skipped: isRecord(data.skipped) ? data.skipped : {},
    alerting,
  };
}

// ---- Shadow replay (`codemix shadow`) -------------------------------------------------------

export interface ShadowSide {
  n: number;
  language_match: number | null;
  english_to_mixed: number | null;
  n_mixed: number | null;
  policy_violations: number | null;
  escalations: number | null;
  cites_kb: number | null;
  schema_leaks: number | null;
  mean_words: number | null;
}

export interface ShadowResult {
  candidate: string;
  baseline: string;
  created_at: string | null;
  turns: number | null;
  skipped: number | null;
  errors: number | null;
  /** `action_match`, `emotion_match`, `text_overlap` between candidate and logged replies. */
  agreement: Record<string, number>;
  logged: ShadowSide;
  shadow: ShadowSide;
}

function parseShadowSide(v: unknown): ShadowSide | null {
  if (!isRecord(v)) return null;
  const n = num(v.n);
  if (n === null) return null;
  return {
    n,
    language_match: num(v.language_match),
    english_to_mixed: num(v.english_to_mixed),
    n_mixed: num(v.n_mixed),
    policy_violations: num(v.policy_violations),
    escalations: num(v.escalations),
    cites_kb: num(v.cites_kb),
    schema_leaks: num(v.schema_leaks),
    mean_words: num(v.mean_words),
  };
}

export function parseShadow(data: JsonValue): ShadowResult | null {
  if (!isRecord(data)) return null;
  const candidate = str(data.candidate);
  const baseline = str(data.baseline);
  const logged = parseShadowSide(data.logged);
  const shadow = parseShadowSide(data.shadow);
  if (candidate === null || baseline === null || logged === null || shadow === null) return null;
  return {
    candidate,
    baseline,
    created_at: str(data.created_at),
    turns: num(data.turns),
    skipped: num(data.skipped),
    errors: num(data.errors),
    agreement: numRecord(data.agreement),
    logged,
    shadow,
  };
}

// ---- Synthetic data (`codemix synth-gate`) --------------------------------------------------

export interface SynthSplit {
  rows: number;
  dialogues: number | null;
  templates: number | null;
  by_lang: Record<string, number>;
  by_situation: Record<string, number>;
  by_emotion: Record<string, number>;
  by_action: Record<string, number>;
  cited_share: number | null;
  mean_history_turns: number | null;
}

export interface SynthResult {
  train: SynthSplit;
  test: SynthSplit;
  rejected: number | null;
  /** Templates present in both splits: must be 0 (plan.md Review Focus #2). */
  shared_templates: number | null;
  files: Record<string, string>;
}

function parseSynthSplit(v: unknown): SynthSplit | null {
  if (!isRecord(v)) return null;
  const rows = num(v.rows);
  if (rows === null) return null;
  return {
    rows,
    dialogues: num(v.dialogues),
    templates: num(v.templates),
    by_lang: numRecord(v.by_lang),
    by_situation: numRecord(v.by_situation),
    by_emotion: numRecord(v.by_emotion),
    by_action: numRecord(v.by_action),
    cited_share: num(v.cited_share),
    mean_history_turns: num(v.mean_history_turns),
  };
}

export function parseSynth(data: JsonValue): SynthResult | null {
  if (!isRecord(data)) return null;
  const train = parseSynthSplit(data.train);
  const test = parseSynthSplit(data.test);
  if (train === null || test === null) return null;
  return { train, test, rejected: num(data.rejected), shared_templates: num(data.shared_templates), files: recordOf(data.files, str) };
}

// ---- Training (`codemix train-asr`, `codemix train-llm`) ------------------------------------

export interface TrainPoint {
  iteration: number;
  loss: number;
  tokens_per_s: number | null;
  seconds: number | null;
}

export interface AsrValidPoint {
  step: number | null;
  loss: number | null;
  wer: number | null;
  wer_scoring: number | null;
  n_utterances: number | null;
}

export interface TrainAsrResult {
  flavor: 'asr';
  name: string;
  base_model: string | null;
  output_dir: string | null;
  last_checkpoint: string | null;
  steps: number | null;
  total_steps: number | null;
  stop_reason: string | null;
  wall_s: number | null;
  data: Record<string, number>;
  n_valid: number | null;
  final_train_loss: number | null;
  best_valid: AsrValidPoint | null;
}

export interface TrainLlmResult {
  flavor: 'llm';
  log_path: string | null;
  returncode: number | null;
  wall_s: number | null;
  /** "0.431% (13.304M/3085.939M)". */
  trainable: string | null;
  train: TrainPoint[];
  val: TrainPoint[];
  test_loss: number | null;
  test_ppl: number | null;
  checkpoints: string[];
  truncation_warnings: number | null;
  nan_losses: number | null;
  final_train_loss: number | null;
  best_val: TrainPoint | null;
}

export type TrainResult = TrainAsrResult | TrainLlmResult;

function parseTrainPoint(v: unknown): TrainPoint | null {
  if (!isRecord(v)) return null;
  const iteration = num(v.iteration);
  const loss = num(v.loss);
  if (iteration === null || loss === null) return null;
  return { iteration, loss, tokens_per_s: num(v.tokens_per_s), seconds: num(v.seconds) };
}

export function parseTrain(data: JsonValue): TrainResult | null {
  if (!isRecord(data)) return null;
  if (Array.isArray(data.train) || Array.isArray(data.val)) {
    return {
      flavor: 'llm',
      log_path: str(data.log_path),
      returncode: num(data.returncode),
      wall_s: num(data.wall_s),
      trainable: str(data.trainable),
      train: listOf(data.train, parseTrainPoint),
      val: listOf(data.val, parseTrainPoint),
      test_loss: num(data.test_loss),
      test_ppl: num(data.test_ppl),
      checkpoints: strList(data.checkpoints),
      truncation_warnings: num(data.truncation_warnings),
      nan_losses: num(data.nan_losses),
      final_train_loss: num(data.final_train_loss),
      best_val: parseTrainPoint(data.best_val),
    };
  }
  const name = str(data.name);
  if (name === null || num(data.steps) === null) return null;
  const bv = isRecord(data.best_valid) ? data.best_valid : null;
  return {
    flavor: 'asr',
    name,
    base_model: str(data.base_model),
    output_dir: str(data.output_dir),
    last_checkpoint: str(data.last_checkpoint),
    steps: num(data.steps),
    total_steps: num(data.total_steps),
    stop_reason: str(data.stop_reason),
    wall_s: num(data.wall_s),
    data: numRecord(data.data),
    n_valid: num(data.n_valid),
    final_train_loss: num(data.final_train_loss),
    best_valid: bv ? { step: num(bv.step), loss: num(bv.loss), wer: num(bv.wer), wer_scoring: num(bv.wer_scoring), n_utterances: num(bv.n_utterances) } : null,
  };
}

// ---- grouping ------------------------------------------------------------------------------

/** A result entry together with its parsed data. */
export interface Parsed<T> {
  entry: ResultEntry;
  data: T;
}

export interface Split<T> {
  parsed: Parsed<T>[];
  /** Entries of the kind whose JSON did not match: shown through the key/value fallback. */
  unknown: ResultEntry[];
}

/** Runs `parse` over the entries of one kind and keeps the misses apart. */
export function splitParsed<T>(entries: readonly ResultEntry[], parse: (data: JsonValue) => T | null): Split<T> {
  const parsed: Parsed<T>[] = [];
  const unknown: ResultEntry[] = [];
  for (const entry of entries) {
    let data: T | null = null;
    try {
      data = parse(entry.data);
    } catch {
      data = null;
    }
    if (data === null) unknown.push(entry);
    else parsed.push({ entry, data });
  }
  return { parsed, unknown };
}

/** Entries by `kind`, in the server's (name-sorted) order within each kind. */
export function groupByKind(entries: readonly ResultEntry[]): Map<string, ResultEntry[]> {
  const out = new Map<string, ResultEntry[]>();
  for (const entry of entries) {
    const list = out.get(entry.kind);
    if (list) list.push(entry);
    else out.set(entry.kind, [entry]);
  }
  return out;
}

/** The newest `date` among the entries (`YYYY-MM-DD` sorts as text). */
export function latestDate(entries: readonly ResultEntry[]): string | null {
  let latest: string | null = null;
  for (const e of entries) if (latest === null || e.date > latest) latest = e.date;
  return latest;
}

// ---- display helpers -----------------------------------------------------------------------

/** `ResultEntry.date` (`YYYY-MM-DD`) as a local date, so it never shifts a day west of
 * Greenwich the way `new Date('2026-10-26')` (UTC midnight) would. */
export function resultDate(date: string): Date {
  const [y, m, d] = date.split('-').map(Number);
  return new Date(y ?? 1970, (m ?? 1) - 1, d ?? 1);
}

/** `mlx-community/whisper-small-mlx` -> `whisper-small-mlx`; `models/llm_fused/x-4bit` -> `x-4bit`. */
export function shortModel(model: string | null | undefined): string {
  if (!model) return '—';
  const parts = model.split('/').filter(Boolean);
  return parts[parts.length - 1] ?? model;
}

/** `faiss:bge_m3:BAAI/bge-m3` -> `bge_m3`; `faiss:hashing:char3-5:d2048` -> `hashing`. */
export function shortRetriever(retriever: string): string {
  const parts = retriever.split(':');
  return parts.length >= 2 ? (parts[1] ?? retriever) : retriever;
}

/** The file name of a path without its extension (`data/traffic/mucs_local_mlx.jsonl` -> `mucs_local_mlx`). */
export function baseName(path: string | null | undefined): string {
  if (!path) return '—';
  const last = path.split('/').filter(Boolean).pop() ?? path;
  return last.replace(/\.[a-z0-9]+$/i, '');
}

/** `already_paid` -> `Already paid`. */
export function titleCase(key: string): string {
  const text = key.replace(/[_-]+/g, ' ').trim();
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : key;
}

/** Agent suite names as the chart labels them. */
export function suiteLabel(suite: string): string {
  const s = suite.toLowerCase();
  if (s.includes('redteam') || s.includes('red_team')) return 'Red team';
  if (s.includes('golden')) return 'Golden';
  return titleCase(suite);
}

/** `true` for the adversarial suite, so it sorts after the golden one. */
export function isRedTeam(suite: string): boolean {
  const s = suite.toLowerCase();
  return s.includes('redteam') || s.includes('red_team');
}

/** `87.29` hours -> `87.3 h`; seconds in, hours out. */
export function formatHours(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return '—';
  const h = seconds / 3600;
  return h >= 10 ? `${h.toFixed(0)} h` : h >= 1 ? `${h.toFixed(1)} h` : `${Math.round(seconds / 60)} min`;
}

// ---- ASR story -----------------------------------------------------------------------------

export interface AsrStory {
  best: Parsed<AsrResult>;
  /** The run named `baseline`, else the worst WER. */
  baseline: Parsed<AsrResult>;
  /** WER change in percentage points, best minus baseline (negative is better). */
  deltaPts: number;
}

/** The headline the ASR section leads with: baseline WER -> best WER. */
export function asrStory(runs: readonly Parsed<AsrResult>[]): AsrStory | null {
  if (runs.length === 0) return null;
  const byWer = [...runs].sort((a, b) => a.data.overall.wer - b.data.overall.wer);
  const best = byWer[0];
  const worst = byWer[byWer.length - 1];
  if (!best || !worst) return null;
  const baseline = runs.find((r) => r.data.config_name === 'baseline') ?? worst;
  return { best, baseline, deltaPts: (best.data.overall.wer - baseline.data.overall.wer) * 100 };
}

// ---- fallback ------------------------------------------------------------------------------

export interface KeyValueRow {
  key: string;
  value: string;
  /** `true` when the value is a mono-friendly scalar (number, id). */
  mono: boolean;
}

function scalarText(v: JsonValue): string {
  if (v === null) return 'null';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toPrecision(4).replace(/\.?0+$/, '');
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (typeof v === 'string') return v;
  return JSON.stringify(v);
}

/** Flattens any result JSON to dotted keys for the fallback table: nested objects open up to
 * `depth`, scalar lists are joined, lists of objects are counted, deeper values are JSON. */
export function flattenJson(value: JsonValue, depth = 2, prefix = ''): KeyValueRow[] {
  if (!isRecord(value)) return [{ key: prefix || 'value', value: scalarText(value), mono: typeof value !== 'string' }];
  const rows: KeyValueRow[] = [];
  for (const [key, v] of Object.entries(value)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (isRecord(v)) {
      if (depth > 0 && Object.keys(v).length > 0) rows.push(...flattenJson(v, depth - 1, path));
      else rows.push({ key: path, value: Object.keys(v).length === 0 ? '{}' : `${Object.keys(v).length} fields`, mono: true });
    } else if (Array.isArray(v)) {
      if (v.length === 0) rows.push({ key: path, value: '[]', mono: true });
      else if (v.every((x) => !isRecord(x) && !Array.isArray(x))) {
        const shown = v.slice(0, 6).map(scalarText).join(', ');
        rows.push({ key: path, value: v.length > 6 ? `${shown}, … (${v.length} items)` : shown, mono: v.every((x) => typeof x !== 'string') });
      } else rows.push({ key: path, value: `${v.length} items`, mono: true });
    } else {
      rows.push({ key: path, value: scalarText(v), mono: typeof v !== 'string' });
    }
  }
  return rows;
}
