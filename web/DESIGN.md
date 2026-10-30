# Codemix Console: design brief

The web UI for the voice agent: a production console in the spirit of observe.ai's product.
It talks only to `codemix serve` (`src/codemix/apps/server/API.md`, `PROTOCOL.md`).

## Look

Dark, quiet, precise. One accent. Big serif numbers and titles, small sans everything else.

Tokens (`src/styles/tokens.css`, `:root` dark; a light theme under `[data-theme="light"]`):

| Token | Dark | Use |
|---|---|---|
| `--bg` | `#0A0A0B` | page |
| `--surface` | `#131316` | cards, sidebar |
| `--surface-2` | `#1A1A1F` | hover rows, inputs |
| `--border` | `#26262C` | hairlines (1px) |
| `--border-strong` | `#34343B` | focused inputs, dividers |
| `--text` | `#F2F2F0` | body |
| `--text-muted` | `#A1A1AA` | secondary |
| `--text-faint` | `#6B6B75` | hints, timestamps |
| `--accent` | `#E4FF4D` | primary action, live states, key numbers (sparingly) |
| `--accent-ink` | `#0A0A0B` | text on accent |
| `--accent-dim` | `rgba(228,255,77,.14)` | accent tint fills |
| `--ok` / `--warn` / `--danger` / `--info` | `#4ADE80` / `#FBBF24` / `#F87171` / `#60A5FA` | states |

Emotion colors (dot + chip tint): neutral `#9CA3AF`, empathetic `#2DD4BF`, cheerful `#E4FF4D`,
firm `#F59E0B`, apologetic `#A78BFA`. Stage colors for the latency timeline: vad `#6B7280`,
asr `#60A5FA`, lid `#A78BFA`, rag `#2DD4BF`, route `#F59E0B`, llm `#E4FF4D`, guard `#F87171`,
tts `#F472B6`. Routes: small `--text-muted`, large `--info`, human `--danger`, clarify `--warn`.

Type: display `"Instrument Serif", Georgia, serif` (page titles, hero numbers, empty-state
headlines); body `Inter, system-ui, sans-serif` 14px / 1.5; mono `"JetBrains Mono", ui-monospace`
for ids, ms, scores. Google Fonts link in `index.html`; the fallbacks must look fine offline.

Shape: cards radius 14px, 1px `--border`, `--surface`; chips radius 999px; buttons 36px tall
(radius 10px); inputs 40px. Spacing on an 8px grid, page padding 24px. No drop shadows on
dark; one soft shadow on popovers. Motion 150ms ease; live states pulse (recording ring,
speaking bars); honour `prefers-reduced-motion`. Focus rings in `--accent` (`:focus-visible`).

## Shell

Left sidebar (232px; 64px icon rail under 1000px; top bar under 720px): wordmark `codemix`
(serif), nav with lucide icons: **Live call** `/`, **Calls** `/calls`, **Evaluations**
`/evals`, **Knowledge** `/kb`. Footer of the sidebar: server status pill (connected /
reconnecting / offline, from `/healthz` + the socket state) and the selected system.

Each page: a header row with a serif title, a one-line muted subtitle, and page actions on the
right; then the content.

## Live call (`/`)

Three regions on wide screens: thread (centre, max 760px), inspector (right, 380px),
composer (bottom of the thread). Under 1000px the inspector becomes a tab above the composer.

- **Header actions:** System select (names + description from `/v1/configs`, with a `loaded`
  dot), scenario, language chip (last LID), call id (mono, click to copy), **New call**.
- **Thread:** caller and agent messages. Caller: "You", text, meta line (`spoken · conf 0.86 ·
  2.1 s` or `typed`), and for spoken turns a compact player of the recorded clip (local
  blob). Agent: "Priya", text (shown the moment the `reply` event lands, before any audio),
  chips: emotion (dot in its color), action, citations (each a chip; click opens a popover with
  the chunk text from `/v1/kb?ids=`), then the reply audio row: while the voice streams in, a
  speaking state (three animated bars by the name, a strip of pulsing bars in the row, played /
  received time, a `live` mark while frames still arrive); at `audio_end` the row becomes the
  scrubbable player (waveform bars, duration) over the WAV; when the browser's autoplay policy
  blocks the audio the row offers a small "Tap to play". `1.9 s` total latency. Scroll pins to
  the newest turn; `aria-live="polite"` on the thread.
- **Composer:** a large round mic button (click to start, click to stop; `Space` held also
  talks) with a live level meter ring and elapsed time while recording; a text field (Enter
  sends) for typed turns; a send button. While the agent works, a status line walks the
  stages ("listening… → transcribing → thinking → speaking") on the actual events: Thinking on
  `transcript`, Speaking on the first audio frame (between `reply` and that frame it shows as
  the next step, hollow dot, not yet pulsing), Ready once the trace is in and playback is over.
- **Inspector tabs** for the selected turn (default: newest): **Timeline** (horizontal stage
  bars in stage colors with ms, cold/warm, the plan budget as a tick, total vs 1,480 ms
  budget; a streamed TTS span also gets an accent tick and the label "first audio at 4.1 s"
  from its `first_audio_ms`), **Retrieval** (chunks with scores, expandable text, the cited ones marked),
  **Routing** (route chip + reason, intent, sentiment, guard violations or "clean", schema
  valid / error, cascaded / regenerated, model versions), **Raw** (pretty JSON of the trace).
- **Empty state:** serif headline "Start a call", the three systems as cards (name,
  description, stage summary), and a hint about the mic and typing.
- **Errors:** toast (top right) plus an inline error row in the thread; the socket
  reconnects with backoff and the status pill shows it.

Audio: capture with `getUserMedia` → `AudioContext` (an `AudioWorklet`; fall back to
`ScriptProcessorNode`) → mono float → resample to 16 kHz → PCM16 → binary frames every
250 ms; `end_of_utterance` on stop. Playback: the server synthesizes and sends the reply a
sentence at a time, so each PCM16 frame between `audio_start` and `audio_end` is played the
moment it arrives (`StreamingPlayer`: an `AudioBuffer` per frame at `sample_rate`, scheduled
flush behind the previous one; a frame that arrives after its slot starts at once, so slow
synthesis means a pause between sentences, never dropped or reordered audio). Playback begins
at the first frame; if the autoplay policy blocks it the card shows "Tap to play" and the next
gesture releases the queue. The frames are also collected into a WAV blob for the scrubbable
player and the thread.

## Calls (`/calls`, `/calls/:id`)

List: a table (time, first caller line, system, language, turns, total latency, flag chips
for low confidence / guard / handoff) with a system filter and a text filter; rows link to
the detail. Detail: the same thread + inspector components as the live page, read-only, with
audio from `/v1/calls/{id}/audio/...`; a header with the call id, system, language, counts.

## Evaluations (`/evals`)

Sections from `/v1/results`, each a card with a serif title, stat tiles and a table or chart:
ASR (WER per system, a horizontal bar chart), Retrieval (recall@4 per embedder × slice),
Dialogue LLM (metrics per config), Routing (quality vs cost table), Agent evals (pass rates per
agent for golden and red-team as grouped bars), Latency (stage p50/p95), Drift (status +
PSI table), Shadow (side by side). Charts are hand-written inline SVG components in
`src/components/charts/` (no chart library): consistent axes, muted gridlines, the accent for
the headline series, stage/emotion colors where they apply, tooltips on hover, ≥ 48px bars.
Unknown result shapes fall back to a key/value table; nothing crashes on a missing file.

## Knowledge (`/kb`)

The scenario's chunks grouped by source document, a search box that hits `/v1/kb?q=` and
shows scores; the chunk id is a mono chip (the same id the agent cites).

## Engineering

React 18 + TypeScript (strict) + Vite + react-router; plain CSS with the tokens (CSS modules
or BEM-style class files per component), no UI kit, no Tailwind; `lucide-react` icons;
`vitest` + Testing Library for component tests. Scripts: `dev` (Vite with `/v1`, `/healthz`
proxied to `http://127.0.0.1:8000`, WebSocket included), `build`, `preview`, `typecheck`
(`tsc --noEmit`), `test`, `lint` (eslint flat config, react-hooks rules). `pnpm` with a
committed lockfile. Node 22. `web/dist` is what `codemix serve` serves.

`src/lib/api.ts` is the only place that knows URLs: typed functions for every route in
`API.md` and the TypeScript mirrors of the domain models (`Transcript`, `AgentReply`, `Trace`,
`StageSpan`, `TrafficRecord`, `CallSummary`, `ConfigInfo`, `Chunk`, `ResultEntry`).
`src/lib/socket.ts` owns the WebSocket (events typed from `PROTOCOL.md`), `src/lib/audio.ts`
the capture/playback helpers. Pages live in `src/pages/<name>/`, shared UI in
`src/components/`. Keep components small; no page reaches into another page's files.
