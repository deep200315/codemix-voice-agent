"""Markdown rendering of a drift report (results/<date>/drift.md)."""

from codemix.domain.drift import DriftReport


def to_markdown(report: DriftReport) -> str:
    levels = {a.feature: a.level for a in report.alerts}
    verdict = "**ALERT**" if report.alerting else "warn" if report.alerts else "ok"
    lines = [
        "### Drift check",
        "",
        f"Reference: `{report.reference or '-'}`. Window: `{report.window or '-'}` "
        f"({report.n_turns} turns). Status: {verdict}.",
        "",
        "| feature | statistic | value | p-value | n ref | n window | status |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in report.stats:
        p = f"{s.p_value:.4f}" if s.p_value is not None else "-"
        status = levels.get(s.feature, "ok")
        lines.append(
            f"| {s.feature} | {s.statistic} | {s.value:.4f} | {p} | {s.n_reference} | "
            f"{s.n_window} | {status} |"
        )
    if report.alerts:
        lines += ["", *(f"- {a.level}: {a.message}" for a in report.alerts)]
    if report.skipped:
        lines += ["", "Skipped:", *(f"- {k}: {why}" for k, why in report.skipped.items())]
    return "\n".join([*lines, ""])
