import { describe, expect, it } from 'vitest';

import type { TrafficRecord } from '@/lib/api';

import { toThreadTurns } from './threadTurns';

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

describe('toThreadTurns', () => {
  it('maps a spoken turn with both clips as URLs, done, 1-based', () => {
    const [turn] = toThreadTurns({ session_id: SESSION, turns: [record()] });

    expect(turn).toMatchObject({
      id: 'tr-1',
      index: 1,
      at: Date.parse('2026-10-30T08:35:00Z'),
      kind: 'spoken',
      callerAudio: `/v1/calls/${SESSION}/audio/tr-1/caller`,
      replyAudio: `/v1/calls/${SESSION}/audio/tr-1/agent`,
      status: 'done',
    });
    expect(turn?.transcript?.text).toBe('Hello andi, ee nela salary late ayyindi');
    expect(turn?.reply?.emotion).toBe('empathetic');
    expect(turn?.trace?.spans).toHaveLength(3);
  });

  it('marks typed turns, which carry their text and a reply clip but no caller clip', () => {
    const typed = record({
      trace_id: 'tr-2',
      transcript: { text: 'Mera EMI kab due hai?', confidence: 1, audio_ms: 0, lang_tags: ['hi-en'] },
      audio_ref: null,
      reply_audio_ref: `audio/${SESSION}/tr-2-agent.wav`,
    });
    const [turn] = toThreadTurns({ session_id: SESSION, turns: [typed] });

    expect(turn).toMatchObject({ kind: 'typed', text: 'Mera EMI kab due hai?', callerAudio: null, replyAudio: `/v1/calls/${SESSION}/audio/tr-2/agent` });
  });

  it('keeps log order and gives trace-less records a per-call key', () => {
    const silent = record({ trace_id: '', transcript: null, route: 'clarify', trace: null, audio_ref: null, reply_audio_ref: null });
    const turns = toThreadTurns({ session_id: SESSION, turns: [record(), silent, record({ trace_id: 'tr-3' })] });

    expect(turns.map((t) => t.id)).toEqual(['tr-1', `${SESSION}#2`, 'tr-3']);
    expect(turns.map((t) => t.index)).toEqual([1, 2, 3]);
    expect(turns[1]).toMatchObject({ transcript: null, trace: null, callerAudio: null, replyAudio: null, status: 'done' });
  });
});
