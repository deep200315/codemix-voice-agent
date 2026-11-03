/** Palettes, labels and budgets shared by chips, the latency timeline and the eval charts
 * (web/DESIGN.md "Look", plan.md §2.4). Values are CSS colors or `var(--token)` references
 * so they work inline (`style={{ color }}`) and in SVG `fill`.
 *
 * A note from the palette validator (skill `dataviz`, run against `--surface #131316`): the
 * stage and emotion hues are not distinguishable by color alone (asr/lid collapse under
 * deutan vision, guard/tts are close for everyone). Always pair them with their text label:
 * a chip carries its name, a timeline bar its stage, a legend its series. Never color-only. */

import type { Action, Emotion, Lang, Route, StageName } from './api';

export const EMOTION_COLORS: Record<Emotion, string> = {
  neutral: 'var(--emotion-neutral)',
  empathetic: 'var(--emotion-empathetic)',
  cheerful: 'var(--emotion-cheerful)',
  firm: 'var(--emotion-firm)',
  apologetic: 'var(--emotion-apologetic)',
};

export const STAGE_COLORS: Record<StageName, string> = {
  vad: 'var(--stage-vad)',
  asr: 'var(--stage-asr)',
  lid: 'var(--stage-lid)',
  rag: 'var(--stage-rag)',
  route: 'var(--stage-route)',
  llm: 'var(--stage-llm)',
  guard: 'var(--stage-guard)',
  tts: 'var(--stage-tts)',
};

export const ROUTE_COLORS: Record<Route, string> = {
  small: 'var(--route-small)',
  large: 'var(--route-large)',
  human: 'var(--route-human)',
  clarify: 'var(--route-clarify)',
};

/** Raw hex values of the dark theme, for the rare place that cannot read CSS variables
 * (canvas drawing, exported SVG). Prefer the `var()` tables above. */
export const STAGE_HEX: Record<StageName, string> = {
  vad: '#6B7280',
  asr: '#60A5FA',
  lid: '#A78BFA',
  rag: '#2DD4BF',
  route: '#F59E0B',
  llm: '#E4FF4D',
  guard: '#F87171',
  tts: '#F472B6',
};

export const EMOTION_HEX: Record<Emotion, string> = {
  neutral: '#9CA3AF',
  empathetic: '#2DD4BF',
  cheerful: '#E4FF4D',
  firm: '#F59E0B',
  apologetic: '#A78BFA',
};

/** Pipeline order, as the timeline draws it. */
export const STAGE_ORDER: readonly StageName[] = ['vad', 'asr', 'lid', 'rag', 'route', 'llm', 'guard', 'tts'];

/** plan.md §2.4 latency budget per stage (ms). Stages the plan does not budget get the
 * small fixed allowance the server observes for them. */
export const STAGE_BUDGET_MS: Record<StageName, number> = {
  vad: 300,
  asr: 250,
  lid: 5,
  rag: 30,
  route: 5,
  llm: 600,
  guard: 5,
  tts: 300,
};

/** The whole turn: ≈1.48 s on the GPU target. */
export const TOTAL_BUDGET_MS = 1480;

export const STAGE_LABELS: Record<StageName, string> = {
  vad: 'VAD',
  asr: 'ASR',
  lid: 'LID',
  rag: 'RAG',
  route: 'Route',
  llm: 'LLM',
  guard: 'Guard',
  tts: 'TTS',
};

export const STAGE_DESCRIPTIONS: Record<StageName, string> = {
  vad: 'Voice activity detection and endpointing',
  asr: 'Speech to text',
  lid: 'Language identification',
  rag: 'Knowledge retrieval',
  route: 'Small / large / human routing',
  llm: 'Dialogue model',
  guard: 'Policy guard',
  tts: 'Text to speech',
};

export const EMOTION_LABELS: Record<Emotion, string> = {
  neutral: 'Neutral',
  empathetic: 'Empathetic',
  cheerful: 'Cheerful',
  firm: 'Firm',
  apologetic: 'Apologetic',
};

export const ACTION_LABELS: Record<Action, string> = {
  continue: 'Continue',
  escalate_human: 'Escalate to human',
  schedule_callback: 'Schedule callback',
  end_call: 'End call',
};

export const ROUTE_LABELS: Record<Route, string> = {
  small: 'Small model',
  large: 'Large model',
  human: 'Human handoff',
  clarify: 'Clarify',
};

export const LANG_LABELS: Record<Lang, string> = {
  'hi-en': 'Hinglish',
  'te-en': 'Tenglish',
  'ta-en': 'Tanglish',
};

/** Chip tone for a state value, so every page colors the same thing the same way. */
export type Tone = 'neutral' | 'accent' | 'ok' | 'warn' | 'danger' | 'info';

export const ROUTE_TONES: Record<Route, Tone> = {
  small: 'neutral',
  large: 'info',
  human: 'danger',
  clarify: 'warn',
};

export const ACTION_TONES: Record<Action, Tone> = {
  continue: 'neutral',
  escalate_human: 'danger',
  schedule_callback: 'info',
  end_call: 'warn',
};

/** Sequential steps of the accent for single-hue magnitude scales (light -> dark). */
export const ACCENT_RAMP: readonly string[] = ['#F7FFC2', '#EEFF8A', '#E4FF4D', '#B8CF2F', '#8A9C1D'];

/** `true` when a stage ran over its plan budget. */
export function overBudget(stage: StageName, ms: number): boolean {
  return ms > STAGE_BUDGET_MS[stage];
}
