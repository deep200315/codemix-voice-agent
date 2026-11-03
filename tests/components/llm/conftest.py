import json
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from codemix.components.llm.openai_client import HttpResponse
from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Emotion, Speaker
from codemix.domain.llm import Message
from codemix.domain.retrieval import Chunk

REPLY_JSON = json.dumps(
    {"text": "Ji, 14 din ka extension mil sakta hai.", "emotion": "Empathetic", "citations": ["p1"]}
)


class FakeChat:
    """Records each (messages, max_tokens, temperature) call and returns canned outputs."""

    def __init__(self, *outputs: str) -> None:
        self.outputs = list(outputs) or [REPLY_JSON]
        self.calls: list[tuple[list[Message], int, float]] = []

    def __call__(self, messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
        self.calls.append((list(messages), max_tokens, temperature))
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]


@pytest.fixture
def prompt(repo_root: Path) -> ScenarioPrompt:
    return load_scenario_prompt("collections", repo_root / "scenarios")


@pytest.fixture
def history() -> list[Turn]:
    return [
        Turn(
            speaker=Speaker.AGENT,
            text="Namaste, main Priya bol rahi hoon.",
            emotion=Emotion.CHEERFUL,
        ),
        Turn(speaker=Speaker.USER, text="Salary late aayi hai, thoda time chahiye."),
    ]


@pytest.fixture
def chunks() -> list[Chunk]:
    return [Chunk(id="p1", text="Extensions up to 14 days, once per loan.", source="kb/policy.md")]


@pytest.fixture
def fake_chat() -> FakeChat:
    return FakeChat()


def completion(content: object) -> HttpResponse:
    body = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}
    return HttpResponse(200, json.dumps(body).encode())


class FakeTransport:
    """Replays queued responses (or raises queued exceptions) and records requests."""

    def __init__(self, *responses: HttpResponse | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[tuple[str, dict[str, Any], dict[str, str], float]] = []

    def __call__(
        self, url: str, body: bytes, headers: dict[str, str], timeout: float
    ) -> HttpResponse:
        self.requests.append((url, json.loads(body), headers, timeout))
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture
def make_transport() -> type[FakeTransport]:
    return FakeTransport


@pytest.fixture
def make_completion() -> Callable[[object], HttpResponse]:
    return completion


class FakeLayer:
    """One layer of an mlx-lm KV cache: only its length matters here."""

    def __init__(self) -> None:
        self.offset = 0

    @property
    def state(self) -> int:
        return self.offset


def feed(cache: list[FakeLayer], n: int) -> None:
    for layer in cache:
        layer.offset += n


class FakeCacheOps:
    """Stands in for `mlx_lm.models.cache`."""

    def __init__(self) -> None:
        self.trimmable = True

    def make_prompt_cache(self, model: object) -> list[FakeLayer]:
        return [FakeLayer(), FakeLayer()]

    def can_trim_prompt_cache(self, cache: list[FakeLayer]) -> bool:
        return self.trimmable


class FakeModel:
    """A model call appends its tokens' KV to the cache; records each prefill pass."""

    def __init__(self) -> None:
        self.passes: list[list[int]] = []

    def __call__(self, tokens: list[list[int]], cache: list[FakeLayer]) -> None:
        self.passes.append(list(tokens[0]))
        feed(cache, len(tokens[0]))


class FakeTokenizer:
    """One token per character, so token prefixes are text prefixes."""

    bos_token = None

    def apply_chat_template(self, msgs: list[dict[str, str]], **kw: Any) -> str:
        assert kw == {"add_generation_prompt": True, "tokenize": False}
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]


class FakeMlxLM:
    """`mlx_lm.stream_generate`: feeds the prompt (and each reply token) into the cache."""

    def __init__(self, reply: str = REPLY_JSON) -> None:
        self.reply = reply
        self.fail = False
        self.calls: list[dict[str, Any]] = []

    def stream_generate(
        self, model: object, tokenizer: object, *, prompt: list[int], max_tokens: int, **kw: Any
    ) -> Iterator[SimpleNamespace]:
        cache = kw.get("prompt_cache") or [FakeLayer()]
        self.calls.append(
            {"prompt": list(prompt), "max_tokens": max_tokens, "cached": cache[0].offset, **kw}
        )
        feed(cache, len(prompt))
        if self.fail:
            raise RuntimeError("generation failed")
        # Like mlx-lm, only the last response says why it stopped: EOS, or max_tokens reached.
        out = self.reply[:max_tokens]
        finish = "length" if len(self.reply) >= max_tokens else "stop"
        for i, ch in enumerate(out):
            feed(cache, 1)
            last = i == len(out) - 1
            yield SimpleNamespace(text=ch, token=ord(ch), finish_reason=finish if last else None)


class FakeSampleUtils:
    """`mlx_lm.sample_utils` of mlx-lm >= 0.20: the real keyword names, as tuples to compare."""

    def make_sampler(self, *, temp: float = 0.0) -> tuple[str, float]:
        return ("sampler", temp)

    def make_logits_processors(
        self, *, repetition_penalty: float | None = None, repetition_context_size: int | None = 20
    ) -> list[tuple[str, float | None, int | None]]:
        return [("repetition_penalty", repetition_penalty, repetition_context_size)]


@pytest.fixture
def fake_mlx_lm() -> FakeMlxLM:
    return FakeMlxLM()


@pytest.fixture
def fake_tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def fake_cache_ops(monkeypatch: pytest.MonkeyPatch) -> FakeCacheOps:
    """Installs fake `mlx_lm.models.cache` and `mlx.core`; no real sampler gets imported."""
    ops = FakeCacheOps()
    mx = SimpleNamespace(array=lambda x: x, eval=lambda x: None)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", ops)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", None)
    return ops


@pytest.fixture
def fake_sample_utils(
    fake_cache_ops: FakeCacheOps, monkeypatch: pytest.MonkeyPatch
) -> FakeSampleUtils:
    """The sampler API of mlx-lm >= 0.20, in place of the `None` that `fake_cache_ops` sets."""
    utils = FakeSampleUtils()
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", utils)
    return utils
