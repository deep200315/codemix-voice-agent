# Voice WebSocket protocol (`/v1/ws`)

Run it with `codemix serve --config configs/baseline.yaml` (default `127.0.0.1:8000`).
`GET /healthz` returns `{"status": "ok"}`. `GET /v1/configs` lists the config names a client
may pick: the default plus every valid YAML beside it, keyed by file stem (the rest of the
HTTP API is in `API.md`). Every JSON message is a Pydantic model in `codemix.domain.events`,
so `parse_event` / `parse_client_message` validate both directions.

## Client → server

| Frame | Meaning |
|---|---|
| binary | Caller audio: 16 kHz, mono, little-endian 16-bit PCM. Any frame size. |
| `{"type": "start", "session_id": "...", "config": "..."}` | Optional, any time. Starts a new call: it clears buffered audio and switches config. Both fields are optional. A new id is generated when `session_id` is missing; reusing an earlier id resumes that dialogue. |
| `{"type": "end_of_utterance"}` | The caller stopped speaking, so run the pipeline on the buffered audio. Endpointing is the client's job. |
| `{"type": "text", "text": "..."}` | A typed caller turn: the pipeline runs on the text instead (no VAD / ASR; `transcript.audio_ms` is 0, `confidence` 1.0) and answers with the same sequence. Blank text is a `bad_message` error. Buffered audio is left alone. |

## Server → client, per turn

Every `end_of_utterance` or `text` gets back either the full sequence below or exactly one
`error`:

1. `{"type": "transcript", "transcript": {...}}`. `transcript` is `null` when VAD found no
   speech; the agent then asks the caller to repeat.
2. `{"type": "reply", "reply": {"text", "emotion", "action", "citations"}}`
3. `{"type": "audio_start", "sample_rate": 24000, "encoding": "pcm16", "channels": 1}`
4. One or more **binary** frames of reply audio: PCM16 at `sample_rate`, 250 ms each by
   default. The last frame may be shorter.
5. `{"type": "audio_end", "n_samples": ..., "n_frames": ...}`
6. `{"type": "latency", "trace": {...}}`: per-stage `ms`, `cold` flag and model version,
   plus `total_ms`.

## Errors

`{"type": "error", "code": "...", "message": "..."}`. The socket stays open afterwards.

| `code` | When |
|---|---|
| `bad_message` | A text frame that is not valid JSON, not a known `type`, or a `text` turn with blank text. |
| `unknown_config` | `start.config` is not listed by `/v1/configs`. The previous config stays. |
| `no_audio` | `end_of_utterance` with no audio since the last one. |
| `bad_audio` | The utterance has an odd byte count, so it is not 16-bit PCM. |
| `utterance_too_long` | Audio went over `max_utterance_s` (default 30 s). Audio is dropped from the moment the limit is crossed, and the error is sent at the next `end_of_utterance`. |
| `pipeline_error` | Loading or running the pipeline raised, for example a missing extra. |

## Notes

- Each config builds its pipeline (and loads its models) the first time a turn uses it.
  Turns on one pipeline run one at a time in a worker thread, off the event loop.
- Every turn is logged in full (record, caller clip, reply clip) under `--log-dir`; API.md
  "Turn log" has the layout and `/v1/calls` reads it back.
- The trace covers `Pipeline.run` only, not the model load, so the first turn's `cold`
  spans show warm-up rather than load time.
- Not streamed yet: the reply audio is synthesized in full before `audio_start` (plan.md
  §2.4 stretch: start TTS at the first sentence).
