import { describe, expect, it } from 'vitest';

import type { CallDetail, CallSummary, TrafficRecord } from '@/lib/api';

import { flagCounts, matchesCall, summarizeCall, summarizeCalls, totalFlags } from './callModel';

const SESSION = '3f9a1c2e5b7d4a6f8c0e1d2b3a4c5d6e';

function record(overrides: Partial<TrafficRecord> = {}): TrafficRecord {
  return {
    session_id: SESSION,
    ts: '2026-10-30T08:35:00Z',
    config_name: 'local_best',
    config_version: 'a1b2c3d4e5f6',
    trace_id: 'tr-1',
    lang: 'hi-en',
    transcript: { text: 'Hello andi, ee nela salary late ayyindi', confidence: 0.86, audio_ms: 2100, lang_tags: ['hi-en'] },
    reply: { text: 'Samajh gayi. Main check karti hoon.', emotion: 'empathetic', action: 'continue', citations: ['policy.md#1'] },
    stage_ms: { asr: 240, llm: 610, tts: 280 },
    cold: false,
    route: 'small',
    flags: { low_confidence: false, guard_triggered: false, handoff: false },
    audio_ref: `audio/${SESSION}/tr-1-caller.wav`,
    reply_audio_ref: `audio/${SESSION}/tr-1-agent.wav`,
    trace: {
      trace_id: 'tr-1',
      total_ms: 1130,
      spans: [
        { stage: 'asr', ms: 240, cold: false, model_version: 'mlx_whisper:small', attributes: {} },
        { stage: 'llm', ms: 610, cold: false, model_version: 'qwen:1.5b', attributes: {} },
        { stage: 'tts', ms: 280, cold: false, model_version: 'kokoro:v1', attributes: {} },
      ],
    },
    ...overrides,
  };
}

describe('summarizeCall', () => {
  const detail: CallDetail = {
    session_id: SESSION,
    turns: [
      record({ ts: '2026-10-30T08:35:00Z', lang: null }),
      record({
        ts: '2026-10-30T08:36:30Z',
        trace_id: 'tr-2',
        transcript: { text: 'Typed', confidence: 1, audio_ms: 0, lang_tags: [] },
        audio_ref: null,
        route: 'large',
        cold: true,
        config_version: 'ffffffffffff',
        flags: { low_confidence: true, guard_triggered: false, handoff: false },
        trace: null,
        stage_ms: { llm: 1800 },
        reply: { text: 'Escalating.', emotion: 'apologetic', action: 'escalate_human', citations: ['policy.md#1', 'faq.md#3'] },
      }),
      record({
        ts: '2026-10-30T08:37:12Z',
        trace_id: 'tr-3',
        transcript: null,
        route: 'human',
        lang: 'te-en',
        flags: { low_confidence: false, guard_triggered: true, handoff: true },
        trace: null,
        stage_ms: { tts: 70 },
      }),
    ],
  };

  it('folds the records into the header facts', () => {
    const facts = summarizeCall(detail);

    expect(facts).toMatchObject({
      sessionId: SESSION,
      configName: 'local_best',
      configVersions: ['a1b2c3d4e5f6', 'ffffffffffff'],
      lang: 'te-en',
      turns: 3,
      spoken: 1,
      typed: 1,
      silent: 1,
      coldTurns: 1,
      startedAt: '2026-10-30T08:35:00Z',
      endedAt: '2026-10-30T08:37:12Z',
      durationMs: 132_000,
      totalMs: 3000,
      avgMs: 1000,
      maxMs: 1800,
      routes: { small: 1, large: 1, human: 1 },
      flags: { low_confidence: 1, guard_triggered: 1, handoff: 1 },
      citations: 2,
    });
  });

  it('copes with an empty call', () => {
    const facts = summarizeCall({ session_id: SESSION, turns: [] });
    expect(facts).toMatchObject({ turns: 0, avgMs: 0, durationMs: 0, startedAt: null, configName: null, lang: null });
  });
});

describe('list helpers', () => {
  const call: CallSummary = {
    session_id: SESSION,
    config_name: 'local_best',
    started_at: '2026-10-30T08:35:00Z',
    last_at: '2026-10-30T08:37:12Z',
    turns: 3,
    lang: 'te-en',
    total_ms: 3000,
    routes: { small: 2, human: 1 },
    flags: { low_confidence: 2, guard_triggered: 0, handoff: 1 },
    first_caller_text: 'Hello andi, ee nela salary late ayyindi',
  };

  it('counts flags and matches text across the visible fields', () => {
    expect(flagCounts(call.flags)).toEqual({ low_confidence: 2, guard_triggered: 0, handoff: 1 });
    expect(flagCounts({ low_confidence: true, guard_triggered: false, handoff: false })).toEqual({ low_confidence: 1, guard_triggered: 0, handoff: 0 });
    expect(totalFlags(call.flags)).toBe(3);
    expect(matchesCall(call, 'SALARY')).toBe(true);
    expect(matchesCall(call, '3f9a1c')).toBe(true);
    expect(matchesCall(call, 'local_best')).toBe(true);
    expect(matchesCall(call, 'te-en')).toBe(true);
    expect(matchesCall(call, '  ')).toBe(true);
    expect(matchesCall(call, 'refund')).toBe(false);
  });

  it('summarizes the visible calls for the stat strip', () => {
    const clean: CallSummary = { ...call, session_id: 'other', turns: 1, total_ms: 400, flags: { low_confidence: 0, guard_triggered: 0, handoff: 0 } };
    expect(summarizeCalls([call, clean])).toEqual({
      calls: 2,
      turns: 4,
      avgTurnMs: 850,
      flagged: 1,
      flags: { low_confidence: 2, guard_triggered: 0, handoff: 1 },
    });
    expect(summarizeCalls([])).toMatchObject({ calls: 0, turns: 0, avgTurnMs: 0, flagged: 0 });
  });
});
