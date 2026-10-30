# Codemix Console

The web UI for the voice agent: a production console (dark, serif titles, one accent) that
talks only to `codemix serve`. Design brief: [`DESIGN.md`](./DESIGN.md). Server contracts:
[`../src/codemix/apps/server/API.md`](../src/codemix/apps/server/API.md) and
[`PROTOCOL.md`](../src/codemix/apps/server/PROTOCOL.md).

## Run

```sh
cd web
pnpm install                       # Node >= 22, pnpm 12; lockfile is committed
pnpm dev                           # Vite on http://localhost:5173
```

`pnpm dev` proxies `/v1/*` (HTTP and the `/v1/ws` WebSocket) and `/healthz` to
`http://127.0.0.1:8000`, so start the server next to it:

```sh
codemix serve --config configs/local_best.yaml      # from the repo root
```

Production build:

```sh
pnpm build                         # type-checks, then writes web/dist
codemix serve --config ...         # serves web/dist at / when it exists (SPA fallback)
```

Other scripts: `pnpm typecheck` (`tsc --noEmit`, app and node configs), `pnpm lint` (ESLint
flat config: typescript-eslint, react-hooks, react-refresh), `pnpm test` (vitest + Testing
Library, jsdom), `pnpm test:watch`, `pnpm preview` (serve `dist` locally).

Stack: React 18 + TypeScript (strict, `noUncheckedIndexedAccess`) + Vite 6 + react-router 6,
plain CSS modules on the tokens in `src/styles/tokens.css`, `lucide-react` icons. No UI kit,
no Tailwind, no chart library.

## Layout

```
web/
  index.html                 fonts (Instrument Serif, Inter, JetBrains Mono), theme bootstrap
  vite.config.ts             react plugin, @/ alias, dev proxy
  vitest.config.ts           jsdom + src/test/setup.ts (jest-dom matchers)
  eslint.config.js           flat config
  tsconfig.app.json          the app (src/); tsconfig.node.json covers the config files
  src/
    main.tsx                 mounts <App/> with the global styles
    app/                     the shell, not a page
      App.tsx                router + ToastProvider; exports `routes` for tests
      Shell.tsx              sidebar / icon rail / top bar, nav, status pill, theme toggle
      PageHeader.tsx         serif title + subtitle + actions (+ backTo, meta)
      RouteError.tsx         errorElement and NotFound
      useServerStatus.ts     polls /healthz every 10 s, merges the socket state
      voiceSocket.ts         the shared VoiceSocket (getVoiceSocket, useSocketState)
      consoleState.ts        useSelectedConfig(): the chosen system, persisted
      theme.ts               dark / light / system, persisted
    components/              shared UI, one folder each (Name.tsx + Name.module.css)
      index.ts               barrel: import { Button, Chip, ... } from '@/components'
    lib/                     framework-free code
      api.ts                 every route in API.md + the domain types + ApiError
      socket.ts              VoiceSocket, parseServerEvent, FrameAssembler
      audio.ts               Recorder, StreamingPlayer, playPcm16, encodeWav, resampling helpers
      format.ts              ms, clock, relative time, numbers
      colors.ts              emotion / stage / route colors, labels, budgets
      ids.ts                 newSessionId() (32 hex), shortId()
      cx.ts                  class-name joiner
    pages/<name>/            one folder per route; owned by that page's agent
      live/LivePage.tsx      /
      calls/CallsPage.tsx    /calls        calls/CallDetailPage.tsx  /calls/:id
      evals/EvalsPage.tsx    /evals
      kb/KbPage.tsx          /kb
    styles/
      tokens.css             every design token, dark + light
      global.css             reset, type scale (.display*, .mono, .muted), focus, motion
    test/setup.ts            vitest setup
    test/fakeAudioContext.ts a Web Audio double for the playback tests
```

## Components

| Component | What it is |
|---|---|
| `Button` | variants `primary` / `secondary` / `ghost` / `danger`, sizes `sm` / `md` (36px) / `lg`, `loading`, `icon` |
| `IconButton` | square icon-only button; `label` is required (aria-label + tooltip); `round` for the mic |
| `Select` | styled native `<select>` with `label`, `hint`, `options`, `prefix` slot (status dot), `size` |
| `Chip` | pill with `tone` (neutral / accent / ok / warn / danger / info), `dot` (true or a color), `pulse`, `mono`; a button when `onClick` is set |
| `Card` | surface with optional `title` (`serifTitle`), `subtitle`, `actions`, `footer`, `padding` |
| `Table<T>` | typed `columns` with `render`, `sortValue`, `width`, `align`, `mono`, `hideBelow`; sticky header, `onRowClick`, `loading` skeletons, `emptyState` |
| `Tabs` / `TabPanel` | ARIA tab list with arrow keys; `line` or `pill` variant; `count` badges |
| `Popover` | anchored panel in a portal; click-outside and Escape close; flips to stay in view |
| `ToastProvider` / `useToast` | `toast({ title, description, tone, action })`, `error(title, err)`, `dismiss`; top right, `aria-live` |
| `AudioPlayer` | `src: Blob | string`; play / pause, scrubbable waveform (RMS bars from the decoded audio, flat fallback), duration, `autoPlay`, `compact` |
| `StatTile` | label, serif `value`, optional `unit`, signed `delta` (`upIsGood`), `hint`, `tone`, `size` |
| `Skeleton` | shimmer block or `lines` |
| `EmptyState` | serif `title`, `body`, `actions`, `icon`, `size`, `tone="danger"` for failed loads |
| `Kbd` | a keyboard key |

Everything renders from the tokens: no raw colors in components, no shadows on dark except the
popover, 150 ms transitions, `prefers-reduced-motion` honoured globally, focus rings in the
accent.

## Libraries

- **`lib/api.ts`** is the only module that knows URLs. `listConfigs`, `listCalls`, `getCall`,
  `callAudioUrl` / `fetchCallAudio`, `listKb`, `searchKb`, `getChunks`, `listResults`,
  `getHealth`, `wsUrl`. Each takes an optional `{ signal }`; failures throw `ApiError`
  (`status`, `detail`, `url`). Domain types: `Transcript`, `AgentReply`, `StageSpan`, `Trace`,
  `TrafficRecord`, `TurnFlags`, `CallSummary`, `CallDetail`, `ConfigInfo`, `ConfigListing`,
  `Chunk`, `KbListing`, `ResultEntry`, plus the enums (`Lang`, `Emotion`, `Action`, `Route`,
  `StageName`). Helpers: `spanOf`, `turnLatencyMs`, `attrList`.
- **`lib/socket.ts`**: `VoiceSocket` (`connect`, `close`, `start({ sessionId, config })`,
  `sendText`, `sendAudioFrame`, `endOfUtterance`, `on` / `off`, `state`, `subscribe`).
  Events, in the per-turn order the server streams them: `transcript` (right after ASR, before
  retrieval and the LLM), `reply` (before any synthesis), `audio_start`, one `audio_frame`
  (`Int16Array`, sample rate) per binary frame as it arrives (the server synthesizes and sends a
  sentence at a time, so frames come in bursts), `audio` (the assembled `{ sampleRate, pcm16 }`),
  `audio_end`, `latency` (the TTS span's `first_audio_ms` attribute is the time to the first
  frame); plus `error`, `state`, `open`, `close`, `protocol_error`. Reconnects with exponential
  backoff and re-sends the last `start`. Use the shared instance from `app/voiceSocket.ts` so the
  sidebar pill reflects it.
- **`lib/audio.ts`**: `Recorder` (`start()`, `stop()` -> the clip, `level`, `onFrame` every
  250 ms as 16 kHz PCM16); `StreamingPlayer` (`start(sampleRate)`, `enqueue(pcm16)` schedules
  each frame flush behind the previous one, or at once when it arrived late, so audio is never
  dropped or reordered; `end()`, `stop()`, `resume()`; `onProgress(played, queued)`, `onDone`,
  `onStateChange`; `state` is `blocked` while the autoplay policy holds the context, released by
  the next user gesture); `playPcm16(pcm16, rate)` -> `{ stop, done }` for a whole clip;
  `encodeWav`, `decodeWav`, `floatTo16kPcm16`, `pcm16ToFloat`, `resample`, `computeWaveform`.
- **`lib/format.ts`**: `formatMs` (`412 ms`, `1.9 s`), `formatClock`, `formatRelative`,
  `formatDateTime`, `formatPercent`, `formatFixed`, `formatCompact`, `formatSigned`.
- **`lib/colors.ts`**: `EMOTION_COLORS`, `STAGE_COLORS`, `ROUTE_COLORS`, `STAGE_ORDER`,
  `STAGE_BUDGET_MS`, `TOTAL_BUDGET_MS` (1,480), the `*_LABELS` tables and chip tones.

## Conventions for page agents

- Own only your page directory (`src/pages/<name>/`). Put page-specific components there;
  anything two pages need goes through a change to `src/components/` agreed with the owner.
  Never reach into another page's files.
- Talk to the server only through `lib/api.ts`, `lib/socket.ts` and `lib/audio.ts`. No raw
  `fetch`, no URL strings, no `new WebSocket` in pages.
- Styling: a CSS module next to each component (`Thing.module.css`), tokens only
  (`var(--surface)`, never hex). Reuse the type scale classes from `global.css`
  (`display display-lg`, `mono`, `muted`, `faint`, `eyebrow`).
- State that more than one page reads lives in `src/app/` (`useSelectedConfig`,
  `useSocketState`); everything else is local to the page.
- Errors: `useToast().error('Could not load calls', err)` plus an inline `EmptyState
  tone="danger"` in the region that failed. Loading: `Skeleton` or `Table loading`.
- Accessibility: every control has a name, lists of live content get `aria-live="polite"`,
  colors never carry meaning alone (chips keep their text, timeline bars their label).
- No new dependencies without listing them in your report; the lockfile is committed.
- Tests: colocated `*.test.ts(x)`; mock `fetch` with `vi.stubGlobal`, drive `VoiceSocket`
  through the `WebSocket` option (see `lib/socket.test.ts`), and play audio through
  `test/fakeAudioContext.ts` (as the `context` option of `StreamingPlayer`, or stubbed as the
  global `AudioContext`).
- The live page's turn state (`pages/live/useLiveCall.ts`) follows the events: `transcribing`
  -> `thinking` (`transcript`) -> `synthesizing` (`reply`: the text shows, the voice is being
  made) -> `speaking` (the first `audio_frame`) -> `done` (`latency`). `useReplyPlayback` plays
  the frames through a `StreamingPlayer` as they arrive; the card shows the animated bars and
  played / received time until `audio_end`, then the scrubbable `AudioPlayer` with the WAV, and
  "Tap to play" when the browser blocked autoplay.
- Before handing off: `pnpm typecheck && pnpm lint && pnpm test && pnpm build`.
