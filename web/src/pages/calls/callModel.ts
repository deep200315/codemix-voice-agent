/** View models for the call pages, as pure functions over `lib/api` types.
 *
 * The detail page folds a call's logged `TrafficRecord`s into the header facts (counts, times,
 * routes, flags); the list page folds `CallSummary` rows into its stat strip and filters them.
 * Flag labels, tones and order live here so the list and the detail colour the same thing the
 * same way. The turns themselves become the live page's `ThreadTurn`s (see `CallTranscript`). */

import { type CallDetail, type CallSummary, type Lang, type Route, type TurnFlags, turnLatencyMs } from '@/lib/api';
import type { Tone } from '@/lib/colors';

// ---- flags ---------------------------------------------------------------------------------

export type FlagName = keyof TurnFlags;

/** Display order: the ASR problem first, then the policy guard, then the outcome. */
export const FLAG_ORDER: readonly FlagName[] = ['low_confidence', 'guard_triggered', 'handoff'];

export const FLAG_LABELS: Record<FlagName, string> = {
  low_confidence: 'Low confidence',
  guard_triggered: 'Guard',
  handoff: 'Handoff',
};

export const FLAG_TONES: Record<FlagName, Tone> = {
  low_confidence: 'warn',
  guard_triggered: 'danger',
  handoff: 'info',
};

/** Flags as counts, from a summary's counts or one turn's booleans. */
export function flagCounts(flags: Record<FlagName, number | boolean>): Record<FlagName, number> {
  return {
    low_confidence: Number(flags.low_confidence),
    guard_triggered: Number(flags.guard_triggered),
    handoff: Number(flags.handoff),
  };
}

/** How many flags a call raised in total (for sorting). */
export function totalFlags(flags: Record<FlagName, number | boolean>): number {
  const counts = flagCounts(flags);
  return counts.low_confidence + counts.guard_triggered + counts.handoff;
}

// ---- one call's facts ----------------------------------------------------------------------

export interface CallFacts {
  sessionId: string;
  /** The config the call ended on, as `GET /v1/calls` reports it. */
  configName: string | null;
  /** Distinct non-empty `config_version` hashes, in order of appearance. */
  configVersions: string[];
  /** The last turn that settled on a language. */
  lang: Lang | null;
  turns: number;
  spoken: number;
  typed: number;
  /** Turns where VAD found no speech. */
  silent: number;
  coldTurns: number;
  startedAt: string | null;
  endedAt: string | null;
  /** First to last turn, in ms (0 for a single turn or unparsable timestamps). */
  durationMs: number;
  totalMs: number;
  avgMs: number;
  maxMs: number;
  routes: Partial<Record<Route, number>>;
  flags: Record<FlagName, number>;
  /** Distinct cited chunk ids across the replies. */
  citations: number;
}

export function summarizeCall(detail: CallDetail): CallFacts {
  const turns = detail.turns;
  const first = turns[0];
  const last = turns[turns.length - 1];
  const routes: Partial<Record<Route, number>> = {};
  const flags: Record<FlagName, number> = { low_confidence: 0, guard_triggered: 0, handoff: 0 };
  const versions: string[] = [];
  const cited = new Set<string>();
  let spoken = 0;
  let typed = 0;
  let silent = 0;
  let coldTurns = 0;
  let totalMs = 0;
  let maxMs = 0;
  for (const rec of turns) {
    if (rec.transcript === null) silent++;
    else if (rec.transcript.audio_ms === 0 && rec.audio_ref === null) typed++;
    else spoken++;
    if (rec.cold) coldTurns++;
    if (rec.route) routes[rec.route] = (routes[rec.route] ?? 0) + 1;
    for (const name of FLAG_ORDER) if (rec.flags[name]) flags[name]++;
    if (rec.config_version && !versions.includes(rec.config_version)) versions.push(rec.config_version);
    for (const id of rec.reply.citations) cited.add(id);
    const ms = turnLatencyMs(rec);
    totalMs += ms;
    if (ms > maxMs) maxMs = ms;
  }
  const started = first ? Date.parse(first.ts) : Number.NaN;
  const ended = last ? Date.parse(last.ts) : Number.NaN;
  const durationMs = Number.isFinite(started) && Number.isFinite(ended) ? Math.max(0, ended - started) : 0;
  return {
    sessionId: detail.session_id,
    configName: last?.config_name ?? null,
    configVersions: versions,
    lang: [...turns].reverse().find((r) => r.lang !== null)?.lang ?? null,
    turns: turns.length,
    spoken,
    typed,
    silent,
    coldTurns,
    startedAt: first?.ts ?? null,
    endedAt: last?.ts ?? null,
    durationMs,
    totalMs,
    avgMs: turns.length ? totalMs / turns.length : 0,
    maxMs,
    routes,
    flags,
    citations: cited.size,
  };
}

// ---- the list's stat strip -----------------------------------------------------------------

export interface CallListStats {
  calls: number;
  turns: number;
  /** Mean turn latency over every turn of every call. */
  avgTurnMs: number;
  /** Calls with at least one flag. */
  flagged: number;
  flags: Record<FlagName, number>;
}

export function summarizeCalls(calls: readonly CallSummary[]): CallListStats {
  let turns = 0;
  let totalMs = 0;
  let flagged = 0;
  const flags: Record<FlagName, number> = { low_confidence: 0, guard_triggered: 0, handoff: 0 };
  for (const call of calls) {
    turns += call.turns;
    totalMs += call.total_ms;
    const counts = flagCounts(call.flags);
    if (counts.low_confidence + counts.guard_triggered + counts.handoff > 0) flagged++;
    for (const name of FLAG_ORDER) flags[name] += counts[name];
  }
  return { calls: calls.length, turns, avgTurnMs: turns ? totalMs / turns : 0, flagged, flags };
}

/** Client-side text filter for the list: caller text, session id, system and language. */
export function matchesCall(call: CallSummary, needle: string): boolean {
  const q = needle.trim().toLowerCase();
  if (!q) return true;
  const fields = [call.first_caller_text, call.session_id, call.config_name, call.lang ?? ''];
  return fields.some((f) => f.toLowerCase().includes(q));
}
