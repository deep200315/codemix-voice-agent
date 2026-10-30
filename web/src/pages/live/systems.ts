/** Helpers over `ConfigInfo` for the system picker and the start cards. */

import type { ConfigInfo } from '@/lib/api';
import { STAGE_LABELS, STAGE_ORDER } from '@/lib/colors';

const STAGE_LABEL: Record<string, string | undefined> = STAGE_LABELS;

/** `[stage, version]` pairs in pipeline order, unknown stages last. */
export function stageEntries(stages: Record<string, string>): Array<[string, string]> {
  const known = STAGE_ORDER.filter((s) => s in stages).map((s): [string, string] => [s, stages[s] ?? '']);
  const other = Object.keys(stages)
    .filter((s) => !(STAGE_ORDER as readonly string[]).includes(s))
    .sort()
    .map((s): [string, string] => [s, stages[s] ?? '']);
  return [...known, ...other].filter(([, version]) => version !== '');
}

export function stageLabel(stage: string): string {
  return STAGE_LABEL[stage] ?? stage.toUpperCase();
}

/** One line: `ASR mlx_whisper:small · LLM mlx:qwen2.5-3b · TTS say`. */
export function stageSummary(stages: Record<string, string>, max = 4): string {
  const entries = stageEntries(stages);
  const shown = entries.slice(0, max).map(([stage, version]) => `${stageLabel(stage)} ${version}`);
  if (entries.length > max) shown.push(`+${entries.length - max}`);
  return shown.join(' · ');
}

/** A one-line description of a browser error from `getUserMedia`. */
export function describeMicError(err: unknown): string {
  if (err instanceof DOMException || (err instanceof Error && 'name' in err)) {
    switch ((err as Error).name) {
      case 'NotAllowedError':
      case 'SecurityError':
        return 'Allow microphone access for this site in the browser and try again.';
      case 'NotFoundError':
      case 'OverconstrainedError':
        return 'No microphone was found.';
      case 'NotReadableError':
      case 'AbortError':
        return 'The microphone is busy in another application.';
    }
  }
  return err instanceof Error && err.message ? err.message : 'The browser could not open the microphone.';
}

/** The config with `name`, if listed. */
export function findConfig(configs: readonly ConfigInfo[] | null | undefined, name: string | null | undefined): ConfigInfo | null {
  if (!configs || !name) return null;
  return configs.find((c) => c.name === name) ?? null;
}
