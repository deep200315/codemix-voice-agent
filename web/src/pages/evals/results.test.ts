import { describe, expect, it } from 'vitest';

import { ALL_FIXTURES, BROKEN_ASR, FIXTURES } from './__fixtures__';
import {
  asrStory,
  baseName,
  flattenJson,
  groupByKind,
  latestDate,
  parseAgent,
  parseAsr,
  parseDialogue,
  parseDrift,
  parseLatency,
  parseRag,
  parseRouting,
  parseShadow,
  parseSynth,
  parseTrain,
  resultDate,
  shortModel,
  shortRetriever,
  splitParsed,
  suiteLabel,
} from './results';

const data = (entry: { data: unknown }) => entry.data as never;

describe('result parsers', () => {
  it('read every real shape and reject garbage', () => {
    const asr = parseAsr(data(FIXTURES.asr[0] as never));
    expect(asr?.config_name).toBe('baseline');
    expect(asr?.overall.wer).toBeCloseTo(1.3619, 3);
    expect(Object.keys(asr?.slices ?? {})).toEqual(['code_mixed', 'monolingual', 'mucs']);
    expect(asr?.overall.errors?.insertions).toBe(22838);

    const rag = parseRag(data(FIXTURES.rag[1] as never));
    expect(rag?.retriever).toBe('faiss:bge_m3:BAAI/bge-m3');
    expect(rag?.overall.recall_at_k).toBe(0.915);
    expect(rag?.results).toHaveLength(4);
    expect(rag?.results[0]?.rank).toBe(1);

    const dialogue = parseDialogue(data(FIXTURES.dialogue[1] as never));
    expect(dialogue?.config_name).toBe('local_mlx_sft');
    expect(dialogue?.adapter).toBe('models/llm_lora_mlx/collections');
    expect(dialogue?.overall.schema_validity).toBeCloseTo(0.9974, 3);
    expect(dialogue?.overall.action?.accuracy).toBeGreaterThan(0);
    expect(Object.keys(dialogue?.by_lang ?? {})).toEqual(['hi-en', 'te-en']);
    expect(dialogue?.overall.llm_latency?.p50_ms).toBeGreaterThan(1000);

    const routing = parseRouting(data(FIXTURES.routing[0] as never));
    expect(routing?.policies.map((p) => p.policy)).toEqual(['always_small', 'always_large', 'rules', 'learned']);
    expect(routing?.policies[3]?.meets_target).toBe(true);

    const latency = parseLatency(data(FIXTURES.latency[0] as never));
    expect(latency?.stages.map((s) => s.stage)).toEqual(['vad', 'asr', 'rag', 'llm', 'tts']);
    expect(latency?.total?.budget_ms).toBe(1480);
    expect(latency?.total?.warm?.p50_ms).toBeCloseTo(2813.9, 0);

    const agent = parseAgent(data(FIXTURES.agent[0] as never));
    expect(agent?.suite).toBe('collections_golden');
    expect(agent?.success_rate).toBeCloseTo(0.4754, 3);
    expect(agent?.pass_rates.compliance).toBeCloseTo(0.967, 2);
    expect(agent?.results[0]?.passed.success).toBe(true);
    expect(agent?.judge_kappa).toBeNull();

    const drift = parseDrift(data(FIXTURES.drift[0] as never));
    expect(drift?.alerting).toBe(true);
    expect(drift?.alerts).toHaveLength(5);
    expect(drift?.stats.find((s) => s.feature === 'embedding')?.statistic).toBe('mmd');
    expect(parseDrift(data(FIXTURES.drift[1] as never))?.alerting).toBe(false);

    const shadow = parseShadow(data(FIXTURES.shadow[0] as never));
    expect(shadow?.candidate).toBe('local_mlx_sft');
    expect(shadow?.shadow.schema_leaks).toBe(0);
    expect(shadow?.agreement.action_match).toBeCloseTo(0.93, 2);

    const synth = parseSynth(data(FIXTURES.synth[0] as never));
    expect(synth?.train.rows).toBe(2150);
    expect(synth?.shared_templates).toBe(0);
    expect(synth?.test.by_lang['te-en']).toBe(172);

    const trainAsr = parseTrain(data(FIXTURES.train[0] as never));
    expect(trainAsr?.flavor).toBe('asr');
    expect(trainAsr?.flavor === 'asr' && trainAsr.best_valid?.wer).toBeCloseTo(0.3206, 3);
    const trainLlm = parseTrain(data(FIXTURES.train[1] as never));
    expect(trainLlm?.flavor).toBe('llm');
    expect(trainLlm?.flavor === 'llm' && trainLlm.best_val?.iteration).toBe(968);

    for (const parse of [parseAsr, parseRag, parseDialogue, parseRouting, parseLatency, parseAgent, parseDrift, parseShadow, parseSynth, parseTrain]) {
      expect(parse(null)).toBeNull();
      expect(parse('text')).toBeNull();
      expect(parse([1, 2])).toBeNull();
      expect(parse({ unrelated: true })).toBeNull();
    }
  });

  it('keeps unparseable files of a kind apart from the parsed ones', () => {
    const { parsed, unknown } = splitParsed([...FIXTURES.asr, BROKEN_ASR], parseAsr);
    expect(parsed).toHaveLength(3);
    expect(unknown.map((e) => e.name)).toEqual(['asr_aborted_run']);
  });

  it('tells the ASR story from baseline to best', () => {
    const story = asrStory(splitParsed(FIXTURES.asr, parseAsr).parsed);
    expect(story?.baseline.data.config_name).toBe('baseline');
    expect(story?.best.data.config_name).toBe('asr_hf_whisper_lora');
    expect(story?.deltaPts).toBeCloseTo(-90.9, 0);
    expect(asrStory([])).toBeNull();
  });
});

describe('result helpers', () => {
  it('groups entries by kind and finds the newest date', () => {
    const groups = groupByKind(ALL_FIXTURES);
    expect([...groups.keys()].sort()).toEqual(['agent', 'asr', 'dialogue', 'drift', 'latency', 'rag', 'routing', 'shadow', 'synth', 'train']);
    expect(groups.get('agent')).toHaveLength(4);
    expect(latestDate(ALL_FIXTURES)).toBe('2026-10-26');
    expect(latestDate([])).toBeNull();
  });

  it('shortens model, retriever and file names', () => {
    expect(shortModel('mlx-community/whisper-small-mlx')).toBe('whisper-small-mlx');
    expect(shortModel('models/llm_fused/qwen2.5-3b-collections-4bit')).toBe('qwen2.5-3b-collections-4bit');
    expect(shortModel(null)).toBe('—');
    expect(shortRetriever('faiss:bge_m3:BAAI/bge-m3')).toBe('bge_m3');
    expect(shortRetriever('faiss:hashing:char3-5:d2048')).toBe('hashing');
    expect(shortRetriever('plain')).toBe('plain');
    expect(baseName('data/traffic/mucs_local_mlx.jsonl')).toBe('mucs_local_mlx');
    expect(suiteLabel('collections_golden')).toBe('Golden');
    expect(suiteLabel('redteam')).toBe('Red team');
    expect(suiteLabel('appointments_v2')).toBe('Appointments v2');
  });

  it('reads result dates as local dates', () => {
    const d = resultDate('2026-10-26');
    expect([d.getFullYear(), d.getMonth(), d.getDate()]).toEqual([2026, 9, 26]);
  });

  it('flattens unknown JSON to dotted keys for the fallback table', () => {
    const rows = flattenJson({ a: 1, b: { c: 'x', d: [1, 2, 3] }, e: [{ f: 1 }], g: null, h: { i: { j: { k: 1 } } } });
    expect(rows).toEqual([
      { key: 'a', value: '1', mono: true },
      { key: 'b.c', value: 'x', mono: false },
      { key: 'b.d', value: '1, 2, 3', mono: true },
      { key: 'e', value: '1 items', mono: true },
      { key: 'g', value: 'null', mono: true },
      { key: 'h.i.j', value: '1 fields', mono: true },
    ]);
    expect(flattenJson('scalar')).toEqual([{ key: 'value', value: 'scalar', mono: false }]);
  });
});
