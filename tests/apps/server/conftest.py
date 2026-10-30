import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from codemix.audio.io import float_to_pcm16
from codemix.domain.events import ErrorEvent, LatencyEvent, ServerEvent, parse_event

SR = 16_000
Received = list[ServerEvent | bytes]


def write_fixture_wav(path: Path, seconds: float, seed: int = 0) -> Path:
    """440 Hz sine + light noise, 16 kHz mono PCM16."""
    t = np.arange(int(seconds * SR)) / SR
    noise = 0.01 * np.random.default_rng(seed).standard_normal(t.size)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(float_to_pcm16(0.3 * np.sin(2 * np.pi * 440 * t) + noise))
    return path


@pytest.fixture
def fixture_pcm(tmp_path: Path) -> Callable[[float], bytes]:
    """PCM16 frames of a freshly written fixture WAV of the given length."""

    def make(seconds: float = 1.0) -> bytes:
        with wave.open(str(write_fixture_wav(tmp_path / "utt.wav", seconds)), "rb") as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SR)
            return w.readframes(w.getnframes())

    return make


@pytest.fixture
def make_client(repo_root: Path, tmp_path: Path) -> Callable[..., Any]:
    """A TestClient over the stub config (FastAPI is imported only by tests that need it).

    Turns are logged under tmp_path unless `log_dir` says otherwise; no console is served.
    """
    from fastapi.testclient import TestClient

    from codemix.apps.server.app import create_app

    def make(**kw: Any) -> TestClient:
        kw.setdefault("log_dir", tmp_path / "traffic")
        kw.setdefault("web_dir", None)
        app = create_app([repo_root / "configs" / "stub.yaml"], repo_root / "scenarios", **kw)
        return TestClient(app)

    return make


def send_utterance(ws: Any, pcm: bytes, chunk_bytes: int = 3_200) -> None:
    """Stream PCM16 in 100 ms binary frames, then end the utterance."""
    for i in range(0, len(pcm), chunk_bytes):
        ws.send_bytes(pcm[i : i + chunk_bytes])
    ws.send_json({"type": "end_of_utterance"})


def receive_turn(ws: Any) -> Received:
    """Every message up to and including the turn's LatencyEvent (or an ErrorEvent)."""
    out: Received = []
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            out.append(message["bytes"])
            continue
        event = parse_event(message["text"])
        out.append(event)
        if isinstance(event, LatencyEvent | ErrorEvent):
            return out


@pytest.fixture
def send() -> Callable[..., None]:
    return send_utterance


@pytest.fixture
def receive() -> Callable[[Any], Received]:
    return receive_turn
