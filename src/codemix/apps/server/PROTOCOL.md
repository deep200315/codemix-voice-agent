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

Every `end_of_utterance` or `text` gets back the sequence below, each event sent as soon as
its stage is done rather than after the whole reply is synthesized, or an `error`:

1. `{"type": "transcript", "transcript": {...}}` as soon as ASR and normalization finish,
   before retrieval and the LLM (for a typed turn: immediately). `transcript` is `null` when
   VAD found no speech; the agent then asks the caller to repeat.
2. `{"type": "reply", "reply": {"text", "emotion", "action", "citations"}}` as soon as the
   dialogue stack (LLM + guard) finishes, before any synthesis.
3. `{"type": "audio_start", "sample_rate": 24000, "encoding": "pcm16", "channels": 1}`
   after `reply` and before the first frame.
4. **Binary** frames of reply audio: PCM16 at `sample_rate`, each at most 250 ms (the
   server's `frame_ms`). The reply is synthesized one sentence at a time; each sentence is
   cut into frames and sent as soon as that sentence is done, so a frame never spans two
   sentences and the last frame of a sentence may be shorter. Start playback at the first
   frame and keep playing as frames arrive, in order, without dropping or reordering any:
   when synthesis is slower than real time there are gaps between sentences, and the UI
   shows "speaking" throughout. A reply that produced no audio sends no frames.
5. `{"type": "audio_end", "n_samples": ..., "n_frames": ...}`: totals over the turn.
6. `{"type": "latency", "trace": {...}}`: per-stage `ms`, `cold` flag and model version,
   plus `total_ms`. The `tts` span's `ms` is the full synthesis time; its attribute
   `first_audio_ms` is the time from the start of synthesis to the first frame.

## Errors

`{"type": "error", "code": "...", "message": "..."}`. The socket stays open afterwards.
A stage can fail after earlier events of the turn went out (a voice that fails on the second
sentence, say): the turn then ends with `error` instead of the remaining events, so a client
treats `error` as the end of the turn, whatever it has already received.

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
  Turns on one pipeline run one at a time in a worker thread, off the event loop; the
  worker reports each stage as it finishes (`services/pipeline/events.py`) and the handler
  forwards it at once.
- Every turn is logged in full (record, caller clip, reply clip) under `--log-dir`; API.md
  "Turn log" has the layout and `/v1/calls` reads it back. The reply clip is the whole
  reply, the same audio the frames carried.
- The trace covers `Pipeline.run` only, not the model load, so the first turn's `cold`
  spans show warm-up rather than load time.
- A `kind: remote` voice streams the same way from its `codemix tts-serve` server
  (`POST /v1/speak?stream=1`, see API.md), so the first sentence of a Parler reply plays
  while the rest is still being synthesized.
