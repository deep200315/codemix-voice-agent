"""WebSocket handler: buffer caller audio, run the pipeline off the event loop, stream the reply.

Wire format and event order: PROTOCOL.md next to this file. The pipeline runs in a worker
thread and reports each stage as it finishes (`PipelineEvents`); the handler forwards them as
they arrive, so the caller hears the first sentence while the rest is still being synthesized.
Every turn, spoken or typed, goes to the server's `TurnLog` (API.md "Turn log") when it has one.
"""

import asyncio
import logging
from dataclasses import dataclass

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from codemix.apps.pipeline_cache import PipelineCache
from codemix.apps.server.errors import ErrorCode, ProtocolError
from codemix.apps.server.session import DEFAULT_MAX_UTTERANCE_S, Session
from codemix.apps.turn_log import TurnLog
from codemix.audio.io import float_to_pcm16
from codemix.domain.base import DomainModel
from codemix.domain.events import (
    AudioEndEvent,
    AudioStartEvent,
    ErrorEvent,
    LatencyEvent,
    ReplyEvent,
    StartMessage,
    TextMessage,
    TranscriptEvent,
    parse_client_message,
)
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript
from codemix.services.pipeline.events import PipelineEvents
from codemix.services.pipeline.pipeline import PipelineResult

log = logging.getLogger(__name__)

DEFAULT_FRAME_MS = 250


@dataclass(frozen=True)
class StreamSettings:
    default_config: str
    max_utterance_s: float = DEFAULT_MAX_UTTERANCE_S
    frame_ms: int = DEFAULT_FRAME_MS


@dataclass(frozen=True)
class AudioChunk:
    """One synthesized sentence of the reply, as PCM16 at `sample_rate`."""

    pcm: bytes
    sample_rate: int


TurnItem = TranscriptEvent | ReplyEvent | AudioChunk


async def _send(ws: WebSocket, event: DomainModel) -> None:
    await ws.send_text(event.model_dump_json())


async def _error(ws: WebSocket, code: ErrorCode, message: str) -> None:
    await _send(ws, ErrorEvent(code=code, message=message))


class QueueEvents:
    """`PipelineEvents` for the worker thread: every item lands on the loop's queue, in order."""

    def __init__(
        self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[TurnItem | None]
    ) -> None:
        self._loop = loop
        self._queue = queue

    def _put(self, item: TurnItem) -> None:
        self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    def on_transcript(self, transcript: Transcript | None) -> None:
        self._put(TranscriptEvent(transcript=transcript))

    def on_reply(self, reply: AgentReply) -> None:
        self._put(ReplyEvent(reply=reply))

    def on_audio(self, chunk: np.ndarray, sample_rate: int) -> None:
        self._put(AudioChunk(float_to_pcm16(chunk), sample_rate))


class TurnSender:
    """Sends one turn in protocol order, cutting each sentence into frames of `frame_ms`.

    A frame never spans two sentences: the last frame of a sentence may be shorter.
    """

    def __init__(self, ws: WebSocket, frame_ms: int) -> None:
        self.ws = ws
        self.frame_ms = frame_ms
        self.audio_started = False
        self.n_samples = 0
        self.n_frames = 0

    async def send(self, item: TurnItem) -> None:
        if not isinstance(item, AudioChunk):
            await _send(self.ws, item)
            return
        if not self.audio_started:
            await self._start_audio(item.sample_rate)
        step = 2 * max(1, item.sample_rate * self.frame_ms // 1000)  # bytes per frame
        for start in range(0, len(item.pcm), step):
            await self.ws.send_bytes(item.pcm[start : start + step])
            self.n_frames += 1
        self.n_samples += len(item.pcm) // 2

    async def finish(self, result: PipelineResult) -> None:
        """`audio_start` if no sentence produced audio, then `audio_end` and `latency`."""
        if not self.audio_started:
            await self._start_audio(result.sample_rate)
        await _send(self.ws, AudioEndEvent(n_samples=self.n_samples, n_frames=self.n_frames))
        await _send(self.ws, LatencyEvent(trace=result.trace))

    async def _start_audio(self, sample_rate: int) -> None:
        await _send(self.ws, AudioStartEvent(sample_rate=sample_rate))
        self.audio_started = True


def _start(session: Session, msg: StartMessage, pipelines: PipelineCache) -> None:
    if msg.config is not None and msg.config not in pipelines:
        raise ProtocolError(
            ErrorCode.UNKNOWN_CONFIG, f"unknown config {msg.config!r}; known: {pipelines.names}"
        )
    session.restart(session_id=msg.session_id, config=msg.config)


def run_turn(
    pipelines: PipelineCache,
    session: Session,
    utterance: np.ndarray | str,
    turn_log: TurnLog | None = None,
    events: PipelineEvents | None = None,
) -> PipelineResult:
    """One caller turn, spoken (16 kHz audio) or typed (text), run and logged.

    `events` hears the stages as they finish. A log entry that fails is reported, not raised:
    a full disk must not break the call.
    """
    if isinstance(utterance, str):
        result = pipelines.run_text(
            session.config, utterance, session_id=session.session_id, events=events
        )
    else:
        result = pipelines.run(
            session.config,
            utterance,
            session.sample_rate,
            session_id=session.session_id,
            events=events,
        )
    if turn_log is not None:
        try:
            turn_log.record(
                result,
                config_name=session.config,
                session_id=session.session_id,
                caller_audio=None if isinstance(utterance, str) else utterance,
            )
        except Exception:
            log.exception(
                "turn %s not logged (session %s)", result.trace.trace_id, session.session_id
            )
    return result


async def stream_turn(
    ws: WebSocket,
    pipelines: PipelineCache,
    session: Session,
    utterance: np.ndarray | str,
    settings: StreamSettings,
    turn_log: TurnLog | None,
) -> None:
    """Run the turn in the threadpool and send its events as they arrive (PROTOCOL.md order).

    The worker hands each event to the loop through a queue; `None` follows once the turn
    (and its log entry) is done. A failure ends the turn with `error` as before, even when
    earlier events of the turn already went out.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[TurnItem | None] = asyncio.Queue()
    events = QueueEvents(loop, queue)
    turn = asyncio.create_task(
        run_in_threadpool(run_turn, pipelines, session, utterance, turn_log, events)
    )
    turn.add_done_callback(lambda _: queue.put_nowait(None))
    sender = TurnSender(ws, settings.frame_ms)
    try:
        while (item := await queue.get()) is not None:
            await sender.send(item)
    except Exception:
        # The socket went away mid-turn. The turn still finishes (and is logged) in its
        # thread; wait for it, so a failure there is logged rather than lost with the task.
        [outcome] = await asyncio.gather(turn, return_exceptions=True)
        if isinstance(outcome, BaseException):
            log.error(
                "pipeline %r failed after the socket closed (session %s): %r",
                session.config,
                session.session_id,
                outcome,
            )
        raise
    try:
        result = turn.result()
    except Exception as e:  # the socket outlives a failed turn
        log.exception("pipeline %r failed (session %s)", session.config, session.session_id)
        await _error(ws, ErrorCode.PIPELINE_ERROR, f"{type(e).__name__}: {e}")
        return
    await sender.finish(result)


async def _on_text(
    ws: WebSocket,
    text: str,
    session: Session,
    pipelines: PipelineCache,
    settings: StreamSettings,
    turn_log: TurnLog | None,
) -> None:
    try:
        msg = parse_client_message(text)
        if isinstance(msg, StartMessage):
            _start(session, msg, pipelines)
            return
        utterance = msg.text if isinstance(msg, TextMessage) else session.take_utterance()
    except ValidationError as e:
        await _error(ws, ErrorCode.BAD_MESSAGE, f"invalid control message: {e.errors()[0]['msg']}")
        return
    except ProtocolError as e:
        await _error(ws, e.code, str(e))
        return
    await stream_turn(ws, pipelines, session, utterance, settings, turn_log)


async def serve_connection(
    ws: WebSocket,
    pipelines: PipelineCache,
    settings: StreamSettings,
    turn_log: TurnLog | None = None,
) -> None:
    await ws.accept()
    session = Session(config=settings.default_config, max_utterance_s=settings.max_utterance_s)
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                session.add_audio(message["bytes"])
            elif message.get("text") is not None:
                await _on_text(ws, message["text"], session, pipelines, settings, turn_log)
    except WebSocketDisconnect:
        return
