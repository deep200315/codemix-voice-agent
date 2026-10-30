"""WebSocket handler: buffer caller audio, run the pipeline off the event loop, stream the reply.

Wire format and event order: PROTOCOL.md next to this file. Every turn, spoken or typed, goes
to the server's `TurnLog` (API.md "Turn log") when it has one.
"""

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
from codemix.services.pipeline.pipeline import PipelineResult

log = logging.getLogger(__name__)

DEFAULT_FRAME_MS = 250


@dataclass(frozen=True)
class StreamSettings:
    default_config: str
    max_utterance_s: float = DEFAULT_MAX_UTTERANCE_S
    frame_ms: int = DEFAULT_FRAME_MS


async def _send(ws: WebSocket, event: DomainModel) -> None:
    await ws.send_text(event.model_dump_json())


async def _error(ws: WebSocket, code: ErrorCode, message: str) -> None:
    await _send(ws, ErrorEvent(code=code, message=message))


async def send_result(ws: WebSocket, result: PipelineResult, frame_ms: int) -> None:
    """transcript, reply, audio_start, binary PCM16 frames, audio_end, latency."""
    await _send(ws, TranscriptEvent(transcript=result.transcript))
    await _send(ws, ReplyEvent(reply=result.reply))
    await _send(ws, AudioStartEvent(sample_rate=result.sample_rate))
    pcm = float_to_pcm16(result.audio)
    step = 2 * max(1, result.sample_rate * frame_ms // 1000)
    n_frames = 0
    for start in range(0, len(pcm), step):
        await ws.send_bytes(pcm[start : start + step])
        n_frames += 1
    await _send(ws, AudioEndEvent(n_samples=len(pcm) // 2, n_frames=n_frames))
    await _send(ws, LatencyEvent(trace=result.trace))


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
) -> PipelineResult:
    """One caller turn, spoken (16 kHz audio) or typed (text), run and logged.

    A log entry that fails is reported, not raised: a full disk must not break the call.
    """
    if isinstance(utterance, str):
        result = pipelines.run_text(session.config, utterance, session_id=session.session_id)
    else:
        result = pipelines.run(
            session.config, utterance, session.sample_rate, session_id=session.session_id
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
    try:
        result = await run_in_threadpool(run_turn, pipelines, session, utterance, turn_log)
    except Exception as e:  # the socket outlives a failed turn
        log.exception("pipeline %r failed (session %s)", session.config, session.session_id)
        await _error(ws, ErrorCode.PIPELINE_ERROR, f"{type(e).__name__}: {e}")
        return
    await send_result(ws, result, settings.frame_ms)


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
