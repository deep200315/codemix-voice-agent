"""MLX LLM latency per prefill mode, e.g. prefix KV-cache reuse off vs on (`codemix bench-llm`).

Each prompt goes to every mode in turn, and the mode that goes first rotates, so thermal
drift on a fanless laptop and first-call effects hit all modes alike. A mode's
`same_tokens` counts the prompts where its output equals the first mode's; with greedy
decoding (the default) cache off vs on must agree on every prompt.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Protocol

from codemix.components.llm.mlx_runner import MlxGeneration
from codemix.domain.latency_eval import LatencyStats
from codemix.domain.llm import Message
from codemix.domain.llm_bench import LlmBenchMode, LlmBenchReport
from codemix.evals.metrics.latency import stats


class GenerationRunner(Protocol):
    def generate(
        self, messages: Sequence[Message], max_tokens: int, temperature: float
    ) -> MlxGeneration: ...


def bench_llm(
    runners: Mapping[str, GenerationRunner],
    prompts: Sequence[Sequence[Message]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    config_name: str = "",
    model: str = "",
    adapter: str | None = None,
    rows_path: str = "",
    on_progress: Callable[[int, int], None] | None = None,
) -> LlmBenchReport:
    if not prompts:
        raise ValueError("no prompts to time")
    names = list(runners)
    runs: dict[str, list[MlxGeneration]] = {name: [] for name in names}
    for i, messages in enumerate(prompts):
        for name in names[i % len(names) :] + names[: i % len(names)]:  # each mode leads in turn
            runs[name].append(runners[name].generate(messages, max_tokens, temperature))
        if on_progress:
            on_progress(i + 1, len(prompts))
    first = next(iter(runs.values()))
    return LlmBenchReport(
        config_name=config_name,
        model=model,
        adapter=adapter,
        rows_path=rows_path,
        n_prompts=len(prompts),
        max_tokens=max_tokens,
        temperature=temperature,
        created_at=datetime.now(UTC),
        modes=tuple(_mode(name, gens, first) for name, gens in runs.items()),
    )


def _stats(values: Sequence[float]) -> LatencyStats:
    out = stats(values)
    if out is None:
        raise ValueError("no timings")
    return out


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _mode(name: str, gens: Sequence[MlxGeneration], first: Sequence[MlxGeneration]) -> LlmBenchMode:
    return LlmBenchMode(
        name=name,
        prefill=_stats([g.prefill_ms for g in gens]),
        decode=_stats([g.decode_ms for g in gens]),
        total=_stats([g.total_ms for g in gens]),
        prompt_tokens=_mean([g.prompt_tokens for g in gens]),
        reused_tokens=_mean([g.reused_tokens for g in gens]),
        generated_tokens=_mean([len(g.token_ids) for g in gens]),
        same_tokens=sum(g.token_ids == f.token_ids for g, f in zip(gens, first, strict=True)),
    )


def _cell(s: LatencyStats) -> str:
    return f"{s.p50_ms:.0f} / {s.p95_ms:.0f}"


def _row(m: LlmBenchMode, n: int) -> str:
    share = m.reused_tokens / m.prompt_tokens if m.prompt_tokens else 0.0
    return (
        f"| {m.name} | {_cell(m.prefill)} | {_cell(m.decode)} | {_cell(m.total)} | "
        f"{m.prompt_tokens:.0f} | {m.reused_tokens:.0f} ({share:.0%}) | "
        f"{m.generated_tokens:.0f} | {m.same_tokens}/{n} |"
    )


def to_markdown(report: LlmBenchReport) -> str:
    first = report.modes[0].name
    return "\n".join(
        [
            f"### MLX LLM prefill modes · `{report.config_name}`",
            "",
            f"{report.n_prompts} prompts from `{report.rows_path}`, `{report.model}`, "
            f"adapter `{report.adapter or 'none'}`, max {report.max_tokens} tokens, "
            f"temperature {report.temperature}, {report.created_at:%Y-%m-%d}. "
            "Cells are p50 / p95 ms.",
            "",
            "| Mode | Prefill | Decode | Total | Prompt tok | Reused tok | Generated tok | "
            f"Same tokens as {first} |",
            "|---|---|---|---|---|---|---|---|",
            *(_row(m, report.n_prompts) for m in report.modes),
            "",
            "- Prefill = until the first generated token; token counts are means per call.",
            "",
        ]
    )
