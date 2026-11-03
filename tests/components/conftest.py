from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from codemix.components.deepgram.client import HttpRequest, HttpResponse
from codemix.config.settings import get_settings
from codemix.domain.registry import ModelStage
from codemix.ops.registry import register, set_stage

RegisteredModel = Callable[[str], tuple[str, str]]


@pytest.fixture
def production_model(tmp_path: Path) -> RegisteredModel:
    """Register a dummy artifact as production in the test's registry: (ref, artifact path)."""

    def make(name: str) -> tuple[str, str]:
        src = tmp_path / "artifacts" / name
        src.mkdir(parents=True)
        (src / "weights.safetensors").write_text("w", encoding="utf-8")
        mv = register(src, name=name, metrics={}, mirror=False)
        set_stage(name, mv.version, ModelStage.PRODUCTION)
        return f"models:/{name}/production", str(get_settings().registry_dir / mv.artifact_path)

    return make


class FakeDeepgramTransport:
    """Stands in for Deepgram's HTTP API: records requests, answers from a script in order.

    Each scripted answer is an `HttpResponse`, an exception to raise (a network failure), or a
    callable taking the request (to answer from what was sent).
    """

    def __init__(self, *answers: object) -> None:
        self.answers = list(answers)
        self.requests: list[HttpRequest] = []

    def __call__(self, req: HttpRequest) -> HttpResponse:
        self.requests.append(req)
        if not self.answers:
            raise AssertionError(f"unexpected request {req.url}")
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            return cast(HttpResponse, answer(req))
        return cast(HttpResponse, answer)


@pytest.fixture
def fake_deepgram() -> type[FakeDeepgramTransport]:
    return FakeDeepgramTransport


@pytest.fixture
def deepgram_key(monkeypatch: pytest.MonkeyPatch) -> str:
    """A fake key in the environment, as a user would set it; the settings re-read it."""
    key = "dg-test-key-0123456789"
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setenv("CODEMIX_DEEPGRAM_API_KEY", key)
    get_settings.cache_clear()
    return key
