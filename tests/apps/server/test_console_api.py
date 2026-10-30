"""The console API (API.md) over the stub config: configs, typed turns, calls, kb, results, SPA."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from codemix.apps.server.schemas import (
    CallDetail,
    CallListing,
    ConfigListing,
    KnowledgeListing,
    ResultListing,
)
from codemix.apps.turn_log import TurnLog
from codemix.components.rag.chunker import chunk_kb
from codemix.domain.enums import Route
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

TYPED = "Hello andi, ee nela salary late ayyindi"


def _turn_log(client: TestClient) -> TurnLog:
    log = client.app.state.turn_log  # type: ignore[attr-defined]
    assert isinstance(log, TurnLog)
    return log


def test_configs_carry_their_descriptions(make_client: MakeClient) -> None:
    listing = ConfigListing.model_validate(make_client().get("/v1/configs").json())
    by_name = {c.name: c for c in listing.configs}
    assert by_name["stub"].description.startswith("Dependency-free stub stages")
    assert by_name["local_best"].description and by_name["local_demo_te"].description
    assert "description" in make_client().get("/v1/configs").json()["configs"][0]


def test_typed_turn_gets_the_same_events_and_is_logged_without_a_caller_clip(
    make_client: MakeClient, receive: Receive
) -> None:
    client = make_client()
    with client.websocket_connect("/v1/ws") as ws:
        ws.send_json({"type": "start", "session_id": "typed-1", "config": "stub"})
        ws.send_json({"type": "text", "text": TYPED})
        turn = receive(ws)
        ws.send_json({"type": "text", "text": "   "})
        [blank] = receive(ws)
        ws.send_json({"type": "text"})
        [missing] = receive(ws)

    events = [m for m in turn if not isinstance(m, bytes)]
    assert [type(e) for e in events] == [
        TranscriptEvent,
        ReplyEvent,
        AudioStartEvent,
        AudioEndEvent,
        LatencyEvent,
    ]
    transcript, reply, start, end, latency = events
    assert transcript.transcript.text == TYPED.lower()  # normalized, never through ASR
    assert transcript.transcript.audio_ms == 0 and transcript.transcript.confidence == 1.0
    assert reply.reply.citations == ("policy-1",)
    assert start.sample_rate == 24_000
    assert end.n_frames == sum(isinstance(m, bytes) for m in turn) > 0
    stages = [s.stage.value for s in latency.trace.spans]
    assert stages == ["lid", "rag", "route", "llm", "guard", "tts"]  # no vad, no asr
    assert isinstance(blank, ErrorEvent) and blank.code == "bad_message"
    assert isinstance(missing, ErrorEvent) and missing.code == "bad_message"

    log = _turn_log(client)
    [rec] = log.log.read()
    assert (rec.session_id, rec.config_name) == ("typed-1", "stub")
    assert rec.trace_id == latency.trace.trace_id and rec.trace == latency.trace
    assert rec.transcript == transcript.transcript and rec.reply == reply.reply
    assert rec.audio_ref is None and log.clip(rec, "caller") is None
    assert rec.reply_audio_ref == f"audio/typed-1/{rec.trace_id}-agent.wav"
    assert log.clip(rec, "agent") == log.root / rec.reply_audio_ref
    assert (log.root / rec.reply_audio_ref).is_file()


def test_calls_list_detail_and_clips(
    make_client: MakeClient, fixture_pcm: Callable[[float], bytes], send: Send, receive: Receive
) -> None:
    client = make_client()
    with client.websocket_connect("/v1/ws") as ws:
        ws.send_json({"type": "start", "session_id": "call-a", "config": "stub"})
        send(ws, fixture_pcm(0.5))
        spoken = receive(ws)
        ws.send_json({"type": "text", "text": "kal tak pay kar dunga"})
        receive(ws)
        ws.send_json({"type": "start", "session_id": "call-b", "config": "stub"})
        ws.send_json({"type": "text", "text": TYPED})
        receive(ws)

    listing = CallListing.model_validate(client.get("/v1/calls").json())
    assert [c.session_id for c in listing.calls] == ["call-b", "call-a"]  # newest first
    b, a = listing.calls
    assert a.turns == 2 and a.config_name == "stub" and a.started_at <= a.last_at
    assert a.first_caller_text == "sir meri salary late aayi hai"  # the stub ASR's line
    assert a.routes == {Route.SMALL: 2} and a.lang is not None
    assert (a.flags.low_confidence, a.flags.guard_triggered, a.flags.handoff) == (0, 0, 0)
    assert b.turns == 1 and b.first_caller_text == TYPED.lower() and b.total_ms > 0

    assert [c["session_id"] for c in client.get("/v1/calls?limit=1").json()["calls"]] == ["call-b"]
    assert client.get("/v1/calls?config=stub").json() == client.get("/v1/calls").json()
    unknown = client.get("/v1/calls?config=nope")
    assert unknown.status_code == 404 and unknown.json()["detail"].startswith("unknown config")
    assert client.get("/v1/calls?limit=0").status_code == 422

    detail = CallDetail.model_validate(client.get("/v1/calls/call-a").json())
    assert detail.session_id == "call-a" and len(detail.turns) == 2
    first, second = detail.turns
    assert isinstance(spoken[-1], LatencyEvent) and first.trace == spoken[-1].trace
    assert a.total_ms == pytest.approx(first.latency_ms + second.latency_ms)
    missing = client.get("/v1/calls/nope")
    assert missing.status_code == 404 and missing.json() == {"detail": "unknown call 'nope'"}

    caller = client.get(f"/v1/calls/call-a/audio/{first.trace_id}/caller")
    assert caller.status_code == 200 and caller.headers["content-type"] == "audio/wav"
    assert caller.content[:4] == b"RIFF" and len(caller.content) > 2 * 8_000  # 0.5 s at 16 kHz
    agent = client.get(f"/v1/calls/call-a/audio/{first.trace_id}/agent")
    assert agent.status_code == 200 and agent.content[:4] == b"RIFF"
    typed_caller = client.get(f"/v1/calls/call-a/audio/{second.trace_id}/caller")
    assert typed_caller.status_code == 404 and "no caller clip" in typed_caller.json()["detail"]
    assert client.get(f"/v1/calls/call-a/audio/{second.trace_id}/agent").status_code == 200
    assert client.get("/v1/calls/call-a/audio/no-such-trace/agent").status_code == 404
    assert client.get(f"/v1/calls/call-b/audio/{first.trace_id}/agent").status_code == 404
    assert client.get(f"/v1/calls/call-a/audio/{first.trace_id}/nobody").status_code == 422


def test_calls_are_empty_until_something_is_logged(make_client: MakeClient) -> None:
    fresh = make_client()  # a log dir with no turns.jsonl yet
    assert fresh.get("/v1/calls").json() == {"calls": []}
    assert fresh.get("/v1/calls/x").status_code == 404
    unlogged = make_client(log_dir=None)
    assert unlogged.get("/v1/calls").json() == {"calls": []}
    assert unlogged.get("/v1/calls/x/audio/y/agent").status_code == 404


def test_kb_lists_searches_and_filters_chunks(
    make_client: MakeClient, receive: Receive, repo_root: Path
) -> None:
    client = make_client()
    expected = chunk_kb(repo_root / "scenarios" / "collections" / "kb")
    listing = KnowledgeListing.model_validate(client.get("/v1/kb").json())
    assert listing.scenario == "collections" and list(listing.chunks) == expected
    assert len(expected) > 10 and all(c.score is None for c in listing.chunks)
    ids = [c.id for c in expected]
    assert len(set(ids)) == len(ids) and ids[0] == "account_information#0"
    assert expected[0].source == "kb/account_information.md"
    assert client.get("/v1/kb?config=stub").json() == client.get("/v1/kb").json()

    picked = client.get("/v1/kb", params={"ids": f"{ids[3]}, {ids[0]},no-such-chunk"})
    assert [c["id"] for c in picked.json()["chunks"]] == [
        ids[0],
        ids[3],
    ]  # KB order, unknown skipped
    assert client.get("/v1/kb?ids=").json()["chunks"] == []

    searched = KnowledgeListing.model_validate(
        client.get("/v1/kb", params={"q": "extension", "k": 2}).json()
    )
    assert [c.id for c in searched.chunks] == ["policy-1"]  # the stub config's retriever
    assert searched.chunks[0].source == "kb/policy.md" and searched.chunks[0].score is None
    assert client.get("/v1/kb", params={"q": "x", "ids": "policy-1"}).json()["chunks"]
    assert client.get("/v1/kb", params={"q": "x", "ids": ids[0]}).json()["chunks"] == []
    assert client.get("/v1/kb", params={"q": "x", "k": 0}).status_code == 422
    unknown = client.get("/v1/kb?config=nope")
    assert unknown.status_code == 404 and "unknown config 'nope'" in unknown.json()["detail"]

    pipelines = client.app.state.pipelines  # type: ignore[attr-defined]
    knowledge = client.app.state.knowledge  # type: ignore[attr-defined]
    assert not pipelines.is_loaded("stub")  # searching built the retriever alone
    built = knowledge.retriever("stub")
    with client.websocket_connect("/v1/ws") as ws:
        ws.send_json({"type": "text", "text": "kal tak"})
        receive(ws)
    assert knowledge.retriever("stub") is pipelines.get("stub").components.retriever
    assert knowledge.retriever("stub") is not built


def test_results_take_the_newest_day_per_name(make_client: MakeClient, tmp_path: Path) -> None:
    results = tmp_path / "results"

    def put(day: str, name: str, data: object) -> Path:
        path = results / day / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    put("2026-10-01", "asr_small", {"wer": 0.5})
    newest = put("2026-10-02", "asr_small", {"wer": 0.4})
    put("2026-10-02", "agent_golden_local_best_text", {"success_rate": 0.9})
    put("2026-10-01", "rag_collections_bge_m3", {"recall": [0.8, 0.9]})
    put("live", "asr_small", {"wer": 0.1})  # live/ and raw/ are not results
    put("2026-10-02/raw", "asr_small", {"wer": 0.2})
    (results / "2026-10-02" / "broken.json").write_text("{not json", encoding="utf-8")
    (results / "2026-10-02" / "asr_small.md").write_text("# a report", encoding="utf-8")
    (results / "traces.jsonl").write_text("{}\n", encoding="utf-8")

    listing = ResultListing.model_validate(
        make_client(results_dir=results).get("/v1/results").json()
    )
    assert [(r.name, r.date.isoformat(), r.kind) for r in listing.results] == [
        ("agent_golden_local_best_text", "2026-10-02", "agent"),
        ("asr_small", "2026-10-02", "asr"),
        ("rag_collections_bge_m3", "2026-10-01", "rag"),
    ]
    assert listing.results[1].data == {"wer": 0.4} and listing.results[1].path == newest.as_posix()
    assert listing.results[2].data == {"recall": [0.8, 0.9]}
    assert make_client(results_dir=tmp_path / "none").get("/v1/results").json() == {"results": []}


def test_built_console_is_served_with_an_spa_fallback(
    make_client: MakeClient, tmp_path: Path
) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>codemix</title>", encoding="utf-8")
    (dist / "assets" / "index-abc.js").write_text("console.log('hi')", encoding="utf-8")
    (dist / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    client = make_client(web_dir=dist)

    for path in ("/", "/calls", "/calls/abc", "/evals", "/kb?q=x", "/no/such/file.js"):
        page = client.get(path)
        assert page.status_code == 200 and page.text.startswith("<!doctype html>"), path
        assert page.headers["content-type"].startswith("text/html")
    js = client.get("/assets/index-abc.js")
    assert js.status_code == 200 and js.text == "console.log('hi')"
    assert client.get("/assets/missing.js").status_code == 404
    assert client.get("/favicon.svg").text == "<svg/>"
    # the API keeps its routes, and its 404s, ahead of the fallback
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/v1/configs").status_code == 200
    for path in ("/v1/nope", "/v1", "/healthz/x"):
        missing = client.get(path)
        assert missing.status_code == 404 and "detail" in missing.json(), path


def test_root_points_at_the_api_until_the_console_is_built(
    make_client: MakeClient, tmp_path: Path
) -> None:
    for client in (make_client(), make_client(web_dir=tmp_path / "not-built")):
        body = client.get("/").json()
        assert body["status"] == "ok" and "/v1/configs" in body["api"] and "console" in body
        assert client.get("/calls").status_code == 404
