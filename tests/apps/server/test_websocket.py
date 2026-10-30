from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from codemix.apps.server.app import create_app
from codemix.audio.io import pcm16_to_float
from codemix.domain.events import (
    AudioEndEvent,
    AudioStartEvent,
    ErrorEvent,
    LatencyEvent,
    ReplyEvent,
    TranscriptEvent,
)

MakeClient = Callable[..., TestClient]
Send = Callable[..., None]
Receive = Callable[[Any], list[Any]]


def _split(turn: list[Any]) -> tuple[list[Any], bytes]:
    """(JSON events in order, concatenated audio frames), checking frames sit inside audio."""
    events = [m for m in turn if not isinstance(m, bytes)]
    kinds = [type(m) for m in turn]
    first, last = kinds.index(AudioStartEvent), kinds.index(AudioEndEvent)
    assert all(k is bytes for k in kinds[first + 1 : last])
    assert bytes not in kinds[:first] + kinds[last + 1 :]
    return events, b"".join(m for m in turn if isinstance(m, bytes))


def test_fixture_wav_streams_transcript_reply_audio_latency_in_order(
    make_client: MakeClient, fixture_pcm: Callable[[float], bytes], send: Send, receive: Receive
) -> None:
    with make_client(frame_ms=200).websocket_connect("/v1/ws") as ws:
        send(ws, fixture_pcm(1.0))
        turn = receive(ws)

    events, audio = _split(turn)
    assert [type(e) for e in events] == [
        TranscriptEvent,
        ReplyEvent,
        AudioStartEvent,
        AudioEndEvent,
        LatencyEvent,
    ]
    transcript, reply, start, end, latency = events
    assert transcript.transcript.text == "sir meri salary late aayi hai"
    assert transcript.transcript.audio_ms == 1000
    assert reply.reply.citations == ("policy-1",)
    assert start.sample_rate == 24_000 and start.encoding == "pcm16"

    n_words = len(reply.reply.text.split())
    assert end.n_samples == len(audio) // 2 == int(24_000 * 0.3 * n_words)
    assert end.n_frames == sum(isinstance(m, bytes) for m in turn)
    assert end.n_frames == -(-end.n_samples // 4_800)  # 200 ms frames, last one partial
    assert np.all(pcm16_to_float(audio) == 0.0)  # the stub TTS speaks silence

    stages = [s.stage for s in latency.trace.spans]
    assert [s.value for s in stages] == ["vad", "asr", "lid", "rag", "route", "llm", "guard", "tts"]
    assert all(s.cold for s in latency.trace.spans)


def test_multi_utterance_session_keeps_dialogue_state(
    make_client: MakeClient, fixture_pcm: Callable[[float], bytes], send: Send, receive: Receive
) -> None:
    client = make_client()
    with client.websocket_connect("/v1/ws") as ws:
        ws.send_json({"type": "start", "session_id": "call-7", "config": "stub"})
        send(ws, fixture_pcm(0.5))
        first = receive(ws)
        send(ws, fixture_pcm(1.5))
        second = receive(ws)

    assert isinstance(first[-1], LatencyEvent) and isinstance(second[-1], LatencyEvent)
    assert all(s.cold for s in first[-1].trace.spans)
    assert not any(s.cold for s in second[-1].trace.spans)
    assert isinstance(second[0], TranscriptEvent) and second[0].transcript is not None
    assert second[0].transcript.audio_ms == 1500
    dialogue = client.app.state.pipelines.get("stub").dialogue  # type: ignore[attr-defined]
    assert dialogue.session("call-7").turn_index == 4


def test_served_turns_go_to_the_turn_log_with_both_clips(
    make_client: MakeClient,
    fixture_pcm: Callable[[float], bytes],
    send: Send,
    receive: Receive,
    tmp_path: Path,
) -> None:
    from codemix.apps.turn_log import TurnLog

    log = TurnLog(tmp_path / "server")
    with make_client(log_dir=log.root).websocket_connect("/v1/ws") as ws:
        ws.send_json({"type": "start", "session_id": "call-9", "config": "stub"})
        for seconds in (0.5, 1.0):
            send(ws, fixture_pcm(seconds))
            turn = receive(ws)
    assert log.log.path == tmp_path / "server" / "turns.jsonl"
    records = log.log.read()
    assert [(r.session_id, r.config_name) for r in records] == [("call-9", "stub")] * 2
    assert [r.cold for r in records] == [True, False]
    assert isinstance(turn[-1], LatencyEvent) and records[-1].trace_id == turn[-1].trace.trace_id
    for rec in records:  # the caller's utterance and the spoken reply, by reference
        assert rec.audio_ref == f"audio/call-9/{rec.trace_id}-caller.wav"
        assert rec.reply_audio_ref == f"audio/call-9/{rec.trace_id}-agent.wav"
        assert (log.root / rec.audio_ref).is_file() and (log.root / rec.reply_audio_ref).is_file()
        assert rec.trace is not None and rec.trace.trace_id == rec.trace_id


def test_end_of_utterance_without_audio_errors_and_socket_stays_open(
    make_client: MakeClient, fixture_pcm: Callable[[float], bytes], send: Send, receive: Receive
) -> None:
    with make_client().websocket_connect("/v1/ws") as ws:
        ws.send_json({"type": "end_of_utterance"})
        [error] = receive(ws)
        send(ws, fixture_pcm(0.5))
        turn = receive(ws)

    assert isinstance(error, ErrorEvent) and error.code == "no_audio"
    assert isinstance(turn[0], TranscriptEvent) and isinstance(turn[-1], LatencyEvent)


def test_bad_control_messages_and_unknown_config_are_errors(
    make_client: MakeClient, fixture_pcm: Callable[[float], bytes], send: Send, receive: Receive
) -> None:
    with make_client().websocket_connect("/v1/ws") as ws:
        ws.send_text("not json")
        [bad_json] = receive(ws)
        ws.send_json({"type": "hangup"})
        [bad_type] = receive(ws)
        ws.send_json({"type": "start", "config": "nope"})
        [unknown] = receive(ws)
        ws.send_bytes(b"\x00\x01\x02")
        ws.send_json({"type": "end_of_utterance"})
        [odd] = receive(ws)
        send(ws, fixture_pcm(0.5))
        turn = receive(ws)

    assert [e.code for e in (bad_json, bad_type, unknown, odd)] == [
        "bad_message",
        "bad_message",
        "unknown_config",
        "bad_audio",
    ]
    assert "baseline" in unknown.message and "stub" in unknown.message
    assert isinstance(turn[-1], LatencyEvent)


def test_utterance_over_the_length_guard_is_discarded(
    make_client: MakeClient, fixture_pcm: Callable[[float], bytes], send: Send, receive: Receive
) -> None:
    with make_client(max_utterance_s=0.5).websocket_connect("/v1/ws") as ws:
        send(ws, fixture_pcm(1.0))
        [error] = receive(ws)
        send(ws, fixture_pcm(0.5))
        turn = receive(ws)

    assert isinstance(error, ErrorEvent) and error.code == "utterance_too_long"
    assert isinstance(turn[0], TranscriptEvent) and turn[0].transcript is not None
    assert turn[0].transcript.audio_ms == 500


def test_pipeline_failures_become_error_events(
    repo_root: Path,
    tmp_path: Path,
    fixture_pcm: Callable[[float], bytes],
    send: Send,
    receive: Receive,
) -> None:
    stub = (repo_root / "configs" / "stub.yaml").read_text(encoding="utf-8")
    (tmp_path / "stub.yaml").write_text(stub, encoding="utf-8")
    broken = stub.replace("scenario: collections", "scenario: no-such-scenario")
    (tmp_path / "broken.yaml").write_text(broken, encoding="utf-8")
    app = create_app([tmp_path / "stub.yaml"], repo_root / "scenarios", web_dir=None)

    with TestClient(app).websocket_connect("/v1/ws") as ws:
        ws.send_json({"type": "start", "config": "broken"})
        send(ws, fixture_pcm(0.5))
        [error] = receive(ws)
        ws.send_json({"type": "start", "config": "stub"})
        send(ws, fixture_pcm(0.5))
        turn = receive(ws)

    assert isinstance(error, ErrorEvent) and error.code == "pipeline_error"
    assert "no-such-scenario" in error.message
    assert isinstance(turn[-1], LatencyEvent)
