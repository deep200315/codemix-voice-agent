from collections.abc import Sequence

import pytest

from codemix.components.llm.mlx_runner import MlxGeneration
from codemix.domain.llm import Message
from codemix.evals.stage.llm_bench import bench_llm, to_markdown

PROMPTS = [[Message(role="user", content=f"turn {i}")] for i in range(3)]


order: list[str] = []


class ScriptedRunner:
    """Replays generations in call order and records what it was asked."""

    def __init__(self, *outs: MlxGeneration, name: str = "") -> None:
        self.outs = list(outs)
        self.name = name
        self.calls: list[tuple[str, int, float]] = []

    def generate(
        self, messages: Sequence[Message], max_tokens: int, temperature: float
    ) -> MlxGeneration:
        order.append(self.name)
        self.calls.append((messages[0].content, max_tokens, temperature))
        return self.outs.pop(0)


def gen(
    prefill: float, decode: float, reused: int = 0, ids: tuple[int, ...] = (1, 2)
) -> MlxGeneration:
    return MlxGeneration("{}", ids, 1000, reused, prefill, decode)


def test_modes_are_timed_on_the_same_prompts() -> None:
    order.clear()
    off = ScriptedRunner(gen(700, 900), gen(800, 1000), gen(900, 1100), name="off")
    on = ScriptedRunner(
        gen(700, 900), gen(600, 1000, 250), gen(500, 1100, 250, ids=(1, 3)), name="on"
    )
    report = bench_llm({"off": off, "on": on}, PROMPTS, max_tokens=64, config_name="c", model="m")
    assert off.calls == on.calls == [(f"turn {i}", 64, 0.0) for i in range(3)]
    assert order == ["off", "on", "on", "off", "off", "on"]  # the leading mode rotates
    by = {m.name: m for m in report.modes}
    assert by["off"].prefill.p50_ms == 800 and by["on"].prefill.p50_ms == 600
    assert by["on"].total.p50_ms == 1600 and by["off"].decode.p95_ms == pytest.approx(1090)
    assert by["on"].reused_tokens == pytest.approx(500 / 3) and by["off"].reused_tokens == 0
    assert by["on"].generated_tokens == 2 and report.n_prompts == 3
    assert (by["off"].same_tokens, by["on"].same_tokens) == (3, 2)  # vs the first mode

    md = to_markdown(report)
    assert "| on | 600 / 690 |" in md and "Same tokens as off |" in md
    assert "| 167 (17%) | 2 | 2/3 |" in md


def test_progress_and_empty_input() -> None:
    seen: list[tuple[int, int]] = []
    bench_llm(
        {"off": ScriptedRunner(gen(1, 1))},
        PROMPTS[:1],
        max_tokens=8,
        on_progress=lambda i, n: seen.append((i, n)),
    )
    assert seen == [(1, 1)]
    with pytest.raises(ValueError, match="no prompts"):
        bench_llm({"off": ScriptedRunner()}, [], max_tokens=8)
