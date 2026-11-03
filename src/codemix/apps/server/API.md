# Console API (v1)

Served by `codemix serve`. The web console in `web/` is the reference client; when `web/dist`
exists the server serves it at `/` (SPA fallback for every path that is not `/v1/*`,
`/healthz`, `/assets/*`). All JSON bodies are Pydantic models under `codemix.domain` or
`codemix.apps.server.schemas`; the WebSocket wire format is in `PROTOCOL.md`.

## Configs and health

| Route | Returns |
|---|---|
| `GET /healthz` | `{"status": "ok"}` |
| `GET /v1/configs` | `{"default": "<name>", "configs": [{"name", "description", "scenario", "agent", "loaded", "stages": {"asr": "mlx_whisper:...", ...}}]}`; `agent` is the scenario persona's name (e.g. Priya, Asha), null if the pack does not load |

`description` is the new optional `PipelineConfig.description` (one sentence for the UI).
`codemix serve --config A.yaml --config B.yaml ...`: the first is the default; with more than
one, only those are exposed; with exactly one, every valid YAML beside it is (today's rule).

## Turns over the WebSocket (`/v1/ws`)

Everything in `PROTOCOL.md`, plus one client message:

```json
{"type": "text", "text": "Hello andi, ee nela salary late ayyindi"}
```

A typed caller turn: the server runs `PipelineCache.run_text` (no VAD / ASR) and answers with
the same event sequence as `end_of_utterance` (`transcript.audio_ms` is 0, `confidence` 1.0).
Blank text is a `bad_message` error.

Events go out as their stages finish: `transcript` before retrieval and the LLM, `reply`
before any synthesis, then the reply audio one sentence at a time, each sentence's frames as
soon as it is synthesized (PROTOCOL.md has the timing). Every turn, spoken or typed, is logged
(below). The `latency` event's `trace` carries every stage span with its attributes: retrieved
`chunk_ids` and `scores`, `query_form` and `native_script` (rag: what the retriever embedded
from the caller turn as heard; without native script every form is the same search), `route`, `reason`, `router`, `intent`, `sentiment` (route),
`schema_valid`, `schema_error`, `cascaded`, `regenerated`, `finish_reason` (llm: "stop", or
"length" when the reply was cut off at max_new_tokens), `violations`, `n_violations`
(guard), `lang` (lid), `audio_s` and `first_audio_ms` (tts: the full synthesis time is the
span's `ms`, the wait for the first frame is `first_audio_ms`), `model_version` per span. The
client already knows its `session_id` (it sends it in `start`; it must generate one so the
call can be opened later under `/calls/<session_id>`).

## Turn log

`codemix serve --log-dir DIR` (default `AppSettings.traffic_dir` = `CODEMIX_TRAFFIC_DIR` =
`data/traffic/server`) writes, per turn:

```
DIR/turns.jsonl                                  one TrafficRecord per line (domain/traffic.py)
DIR/audio/<session_id>/<trace_id>-caller.wav     the caller's utterance, 16 kHz (spoken turns)
DIR/audio/<session_id>/<trace_id>-agent.wav      the spoken reply, at the TTS sample rate
```

`TrafficRecord.audio_ref` / `reply_audio_ref` are those paths relative to DIR. The record
carries the full `trace`. This is `apps/turn_log.py:TurnLog` (moved from `apps/demo/log.py`;
the Gradio demo keeps using it). `codemix drift --window DIR/turns.jsonl` and
`codemix shadow --traffic DIR/turns.jsonl` read the same file.

## Calls

| Route | Returns |
|---|---|
| `GET /v1/calls?limit=50&config=<name>` | `{"calls": [CallSummary, ...]}`, newest first |
| `GET /v1/calls/{session_id}` | `{"session_id", "turns": [TrafficRecord, ...]}` in log order; 404 if unknown |
| `GET /v1/calls/{session_id}/audio/{trace_id}/{caller\|agent}` | `audio/wav`; 404 if that clip was not kept |

```
CallSummary = {
  "session_id": str, "config_name": str, "started_at": datetime, "last_at": datetime,
  "turns": int, "lang": Lang | null (the last turn's: "hi-en", "te-en" or "ta-en"), "total_ms": float (sum of turn latencies),
  "routes": {"small": 3, "human": 1, ...}, "flags": {"low_confidence": 1, "guard_triggered": 0, "handoff": 1},
  "first_caller_text": str (the first transcript, for the list)
}
```

## Knowledge base

| Route | Returns |
|---|---|
| `GET /v1/kb?config=<name>` | every chunk of that config's scenario: `{"scenario", "chunks": [{"id", "text", "source", "score": null}]}`, in KB order |
| `GET /v1/kb?config=<name>&q=<text>&k=6` | the config's retriever's top-k for `q`, with `score` |
| `GET /v1/kb?config=<name>&ids=a%231,b%232` | just those chunks (citation popovers); unknown ids are skipped |

`config` defaults to the server's default config. Listing all chunks uses
`components.rag.chunker.chunk_kb` on the scenario's `kb_dir`, so it needs no index; `q` builds
the config's retriever on first use (same lazy rule as the pipelines).

## Results

| Route | Returns |
|---|---|
| `GET /v1/results` | `{"results": [{"name", "date", "kind", "path", "data"}, ...]}` |

One entry per result name, the newest date wins: every `results/<YYYY-MM-DD>/<name>.json`
(not `raw/`, not `live/`). `kind` is the name's first `_`-separated token (`asr`, `rag`,
`dialogue`, `routing`, `latency`, `agent`, `drift`, `shadow`, `synth`, `train`). `data` is the
file's JSON as is. The frontend knows the shapes; the server does not interpret them.

## Errors

JSON `{"detail": "..."}` with 404 for unknown calls, configs, clips; 422 from validation.

## TTS server (`codemix tts-serve`)

A separate, stdlib-only server (`apps/tts_server.py`, default `127.0.0.1:8790`) that puts one
config's TTS stage behind HTTP, for a voice whose dependencies clash with the rest of the stack
(Indic Parler-TTS in its own venv). A pipeline reaches it with `tts: {kind: remote}`.

| Route | Returns |
|---|---|
| `GET /healthz` | `{"ok": true, "sample_rate": 44100, "voice": "ParlerTTS"}` |
| `POST /v1/speak` with `{"text", "emotion", "lang"}` | `audio/wav` (16-bit PCM at the voice's rate), the whole reply |
| `POST /v1/speak?stream=1`, same body | `application/octet-stream`, chunked: a JSON header line `{"sample_rate": N}`, then raw PCM16 for sentence 1, 2, ..., one transfer chunk per sentence, flushed as that sentence is synthesized |

`RemoteTTS.speak_stream` (`components/tts/remote.py`) reads the stream one chunk at a time, so
the pipeline sends the first sentence while the server works on the next; `speak` is the
concatenation. Errors: 400 for a bad body or text over 2000 characters, 500 (JSON `{"error"}`)
when the voice fails; with `stream=1` a voice that fails on a later sentence ends the body
without its terminating chunk, which the client reports as a cut-short stream. Synthesis is
serialized one sentence at a time, so two concurrent streams interleave.
