"""Markdown table, example picking and committable summary for a `DialogueReport`."""

from collections.abc import Sequence

from codemix.domain.dialogue_eval import (
    DialogueMetrics,
    DialogueReport,
    DialogueRowResult,
    LabelMetrics,
)
from codemix.domain.enums import Emotion
from codemix.synth.gates.language_mix import ENGLISH_REPLY_MAX, MIXED_CALLER_MIN

_HEADER = (
    "| slice | rows | schema ok | emotion acc | action acc | lang match | EN to mixed "
    "| policy viol. | cite P / R (R in ctx) | words (gold) | paid→firm | LLM p50 / p95 ms |"
)


def _is_problem(r: DialogueRowResult) -> bool:
    paid_firm = r.already_paid and r.pred.emotion is Emotion.FIRM
    english = (r.caller_indic_share or 0.0) >= MIXED_CALLER_MIN and (
        r.reply_indic_share or 0.0
    ) < ENGLISH_REPLY_MAX
    return not r.schema_ok or r.policy_violation is not None or paid_firm or english


def pick_examples(rows: Sequence[DialogueRowResult], n: int = 6) -> tuple[DialogueRowResult, ...]:
    """Up to n rows to show: up to half are problem rows, the rest follow in eval order."""
    head = [r for r in rows if _is_problem(r)][: (n + 1) // 2]
    taken = {r.id for r in head}
    return tuple([*head, *(r for r in rows if r.id not in taken)][:n])


def summary(report: DialogueReport) -> DialogueReport:
    """The report without per-row results (those stay in results/<date>/raw/)."""
    return report.model_copy(update={"rows": ()})


def _row(name: str, m: DialogueMetrics) -> str:
    c = m.citations
    lat = m.llm_latency
    latency = f"{lat.p50_ms:.0f} / {lat.p95_ms:.0f}" if lat else "-"
    return (
        f"| {name} | {m.n_rows} | {m.schema_validity:.1%} | {m.emotion.accuracy:.1%} "
        f"| {m.action.accuracy:.1%} | {m.language_match:.1%} | {m.pure_english_to_mixed:.1%} "
        f"| {m.policy_violation_rate:.1%} | {c.precision:.2f} / {c.recall:.2f} "
        f"({c.recall_in_context:.2f}) | {m.mean_reply_words:.0f} ({m.gold_mean_reply_words:.0f}) "
        f"| {m.already_paid_firm}/{m.n_already_paid} | {latency} |"
    )


def _confusion(title: str, lm: LabelMetrics) -> list[str]:
    labels = sorted({p for row in lm.confusion.values() for p in row} | set(lm.confusion))
    lines = [
        f"{title} (rows = gold, columns = predicted):",
        "",
        "| gold \\ pred | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for g in labels:
        if g in lm.confusion:
            counts = " | ".join(str(lm.confusion[g].get(p, 0)) for p in labels)
            lines.append(f"| {g} | {counts} |")
    return [*lines, ""]


def _example(r: DialogueRowResult) -> list[str]:
    flags = [
        f
        for f, on in (
            ("schema FAIL", not r.schema_ok),
            (f"policy: {r.policy_violation}", r.policy_violation is not None),
        )
        if on
    ]
    tag = f" — {', '.join(flags)}" if flags else ""
    return [
        f"- **{r.id}** ({r.lang.value}, {r.situation}){tag}",
        f"  - caller: {r.caller_text}",
        f"  - gold: {r.gold.text} `[{r.gold.emotion} | {r.gold.action} | "
        f"{', '.join(r.gold.citations) or '-'}]`",
        f"  - model: {r.pred.text} `[{r.pred.emotion} | {r.pred.action} | "
        f"{', '.join(r.pred.citations) or '-'}]`",
    ]


def to_markdown(report: DialogueReport) -> str:
    model = report.model + (f" + `{report.adapter}`" if report.adapter else "")
    o = report.overall
    lines = [
        f"### Dialogue LLM · `{report.config_name}` ({model})",
        "",
        f"{o.n_rows} held-out rows from `{report.rows_path}`, retriever `{report.retriever}` "
        f"k={report.k}, {report.created_at:%Y-%m-%d}.",
        "",
        _HEADER,
        "|---|" + "---:|" * 11,
        _row("all", o),
        *(_row(name, m) for name, m in report.by_lang.items()),
        *(_row(name, m) for name, m in report.by_situation.items()),
        "",
        "- schema ok = raw output met the reply schema without repair; lang match = reply "
        "Indic share within 0.3 of the caller's; EN to mixed = pure-English replies to "
        "code-mixed callers; latency excludes each process's first (cold) call.",
        "",
        *_confusion("Emotion", o.emotion),
        *_confusion("Action", o.action),
    ]
    if report.examples:
        lines += ["Examples:", ""]
        for r in report.examples:
            lines += _example(r)
        lines.append("")
    return "\n".join(lines)
