/** `GET /v1/results` entries built from trimmed copies of the real result files (a few rows
 * each), with the names and dates they had under `results/`, so `kind` parses as the server
 * derives it. Regenerate with scratch `make_fixtures.py` when the report shapes change. */

import type { JsonValue, ResultEntry } from '@/lib/api';

import agentGoldenLocalBest from './agent_golden_local_best.json';
import agentGoldenLocalMlx from './agent_golden_local_mlx.json';
import agentRedteamLocalBest from './agent_redteam_local_best.json';
import agentRedteamLocalMlx from './agent_redteam_local_mlx.json';
import asrBaseline from './asr_baseline.json';
import asrLoopGuard from './asr_loop_guard.json';
import asrLora from './asr_lora.json';
import dialogueBase from './dialogue_base.json';
import dialogueSft from './dialogue_sft.json';
import driftMucsTraffic from './drift_mucs_traffic.json';
import driftSynthTest from './drift_synth_test.json';
import latencyLocalMlx from './latency_local_mlx.json';
import ragBgeM3 from './rag_bge_m3.json';
import ragHashing from './rag_hashing.json';
import routing from './routing.json';
import shadow from './shadow.json';
import synth from './synth.json';
import trainAsr from './train_asr.json';
import trainLlm from './train_llm.json';

/** `data` is typed loosely because TypeScript infers optional keys for JSON objects whose
 * siblings differ (agent cases with and without a `groundedness` score); the files are JSON. */
export function entry(name: string, date: string, data: unknown): ResultEntry {
  return { name, date, kind: name.split('_', 1)[0] ?? name, path: `results/${date}/${name}.json`, data: data as JsonValue };
}

export const FIXTURES = {
  asr: [
    entry('asr_baseline_mucs_hi-en_test', '2026-10-10', asrBaseline),
    entry('asr_asr_hf_whisper_lora_mucs_hi-en_test', '2026-10-26', asrLora),
    entry('asr_asr_mlx_loop_guard_mucs_hi-en_test', '2026-10-26', asrLoopGuard),
  ],
  rag: [entry('rag_collections_hashing', '2026-10-10', ragHashing), entry('rag_collections_bge_m3', '2026-10-23', ragBgeM3)],
  dialogue: [entry('dialogue_base_test', '2026-10-25', dialogueBase), entry('dialogue_sft_test', '2026-10-25', dialogueSft)],
  routing: [entry('routing_router_labels', '2026-10-26', routing)],
  latency: [entry('latency_local_mlx_mucs', '2026-10-25', latencyLocalMlx)],
  agent: [
    entry('agent_collections_golden_local_best_text', '2026-10-26', agentGoldenLocalBest),
    entry('agent_collections_golden_local_mlx_text', '2026-10-26', agentGoldenLocalMlx),
    entry('agent_redteam_local_best_text', '2026-10-26', agentRedteamLocalBest),
    entry('agent_redteam_local_mlx_text', '2026-10-26', agentRedteamLocalMlx),
  ],
  drift: [entry('drift_mucs_traffic', '2026-10-26', driftMucsTraffic), entry('drift_synth_test', '2026-10-26', driftSynthTest)],
  shadow: [entry('shadow_sft_on_mucs', '2026-10-26', shadow)],
  synth: [entry('synth_collections', '2026-10-23', synth)],
  train: [entry('train_asr_lora_whisper_small', '2026-10-26', trainAsr), entry('train_llm_lora_mlx', '2026-10-25', trainLlm)],
} satisfies Record<string, ResultEntry[]>;

export const ALL_FIXTURES: ResultEntry[] = Object.values(FIXTURES).flat();

/** A file of a known kind whose JSON is not the report (an aborted run, say). */
export const BROKEN_ASR: ResultEntry = entry('asr_aborted_run', '2026-10-27', { note: 'crashed before scoring', partial: [1, 2, 3] });

/** A kind no section knows. */
export const UNKNOWN_KIND: ResultEntry = entry('mos_listening_sets', '2026-10-30', { systems: { local_best: { mos: 3.8 } }, raters: 5 });
