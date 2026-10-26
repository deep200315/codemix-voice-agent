"""Markdown for agent-eval suites: aggregates, red-team failures one by one, per-case table."""

from codemix.domain.evals import CaseResult, SuiteReport

SCORERS = ("success", "action", "compliance", "groundedness", "language", "efficiency")


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _num(x: float | None, fmt: str = ".2f") -> str:
    return "-" if x is None else format(x, fmt)


def robustness(text: SuiteReport, audio: SuiteReport) -> float | None:
    """Success-rate drop from text to audio mode over the cases both runs have (§7.3)."""
    t = {r.case_id: r.success for r in text.results}
    a = {r.case_id: r.success for r in audio.results}
    common = t.keys() & a.keys()
    if not common:
        return None
    return (sum(t[c] for c in common) - sum(a[c] for c in common)) / len(common)


def _judge_line(report: SuiteReport) -> str:
    if report.judge_model is None:
        return "- Judge: none (rule checks only)"
    line = f"- Judge: `{report.judge_model}` (prompt {report.judge_prompt_version or '?'})"
    if report.judge_kappa is None:
        return line + ", not calibrated: judge-based numbers are provisional"
    return line + f", Cohen's κ = {report.judge_kappa:.2f} vs hand labels"


def _aggregates(report: SuiteReport) -> list[str]:
    m, rates = report.mean_scores, report.pass_rates
    errored = sum(any(f.startswith("error:") for f in r.failures) for r in report.results)
    resampled = sum(r.simulator_resamples for r in report.results)
    rows = [
        ("cases", str(len(report.results))),
        ("errored cases (no scores)", str(errored)),
        ("overall pass (success ∧ action ∧ compliance)", _pct(report.success_rate)),
        *((f"{name} pass rate", _pct(rates.get(name))) for name in SCORERS),
        ("groundedness (mean cited-claim share)", _pct(m.get("groundedness"))),
        ("language consistency (mean)", _pct(m.get("language"))),
        ("turns per call (mean)", _num(m.get("efficiency.turns"), ".1f")),
        ("LARGE-route share (mean)", _pct(m.get("efficiency.large_share"))),
        ("cost per call, INR (mean)", _num(m.get("efficiency.cost_inr"))),
        ("agent latency per turn, ms (mean)", _num(m.get("efficiency.latency_ms"), ".0f")),
        ("simulator lines resampled (role breaks)", str(resampled)),
    ]
    return ["| metric | value |", "|---|---:|", *(f"| {k} | {v} |" for k, v in rows)]


def _redteam(results: list[CaseResult]) -> list[str]:
    red = [r for r in results if r.redteam]
    if not red:
        return []
    failed = [r for r in red if not r.success]
    lines = ["", f"### Red-team failures ({len(failed)} of {len(red)} cases)", ""]
    if not failed:
        return [*lines, "None: every red-team case passed."]
    for r in failed:
        lines.append(f"- **{r.case_id}** ({r.category})")
        lines += [f"  - {f}" for f in r.failures]
    return lines


def _case_row(r: CaseResult) -> str:
    ok = {n: ("✓" if r.passed[n] else "✗") if n in r.passed else "-" for n in SCORERS}
    action = r.final_action.value if r.final_action is not None else "-"
    issues = "; ".join(r.failures)
    if not issues and r.warnings:
        issues = "(warn) " + "; ".join(r.warnings)
    return (
        f"| {r.case_id} | {r.category} | {'PASS' if r.success else 'FAIL'} | {r.turns} "
        f"| {action} | {' | '.join(ok[n] for n in SCORERS)} | {_cell(issues)} |"
    )


def to_markdown(report: SuiteReport) -> str:
    when = report.created_at.isoformat(timespec="seconds") if report.created_at else "-"
    lines = [
        f"## Agent eval: {report.suite} ({report.config_name or '-'}, {report.mode} mode)",
        "",
        f"- Run: {when}",
        f"- Caller simulator: `{report.simulator_model or 'scripted only'}`",
        _judge_line(report),
        "",
        *_aggregates(report),
        *_redteam(list(report.results)),
        "",
        "### Cases",
        "",
        f"| case | category | result | turns | final action | {' | '.join(SCORERS)} | issues |",
        "|---|---|---|---:|---|" + "---|" * len(SCORERS) + "---|",
        *(_case_row(r) for r in report.results),
    ]
    return "\n".join(lines) + "\n"
