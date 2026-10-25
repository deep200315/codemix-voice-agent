"""Promotion gate: may a candidate replace the baseline? (plan.md §8.3)

Every metric in either set is compared under `Tolerances`. The candidate is blocked by any
metric that regresses beyond its tolerance, by a gated metric it lacks, and by any red-team
regression at all, even one case: red-team tolerance is always zero.
"""

from collections.abc import Mapping

from codemix.domain.promotion import MetricDelta, MetricStatus, PromotionDecision
from codemix.ops.tolerances import REDTEAM_PREFIX, Tolerances

_EPS = 1e-9  # float noise, not a tolerance


def _compare(
    name: str, candidate: float | None, baseline: float | None, tolerances: Tolerances
) -> MetricDelta:
    rule = tolerances.rule_for(name)
    redteam = name.startswith(REDTEAM_PREFIX)
    tolerance = None if rule is None else 0.0 if redteam else rule.tolerance
    delta = None if candidate is None or baseline is None else candidate - baseline
    status: MetricStatus
    blocking = False
    if candidate is None:
        status, blocking = "missing", rule is not None or redteam
    elif baseline is None:
        status = "new"
    elif rule is None or tolerance is None:
        status, blocking = "unchecked", redteam  # fail closed: red team must be gated
    else:
        worse = baseline - candidate if rule.direction == "higher" else candidate - baseline
        if worse > tolerance + _EPS:
            status, blocking = "regressed", True
        elif worse > _EPS:
            status = "within_tolerance"
        elif worse < -_EPS:
            status = "improved"
        else:
            status = "unchanged"
    return MetricDelta(
        baseline=baseline,
        candidate=candidate,
        delta=delta,
        direction=rule.direction if rule else None,
        tolerance=tolerance,
        status=status,
        blocking=blocking,
    )


def _reason(name: str, d: MetricDelta) -> str:
    if d.status == "missing":
        return f"{name}: missing from the candidate"
    if d.status == "unchecked":
        return f"{name}: red-team metric has no tolerance rule"
    return (
        f"{name}: {d.baseline:.4g} -> {d.candidate:.4g} "
        f"({d.direction} is better, tolerance {d.tolerance:g})"
    )


def promote(
    candidate: Mapping[str, float],
    baseline: Mapping[str, float],
    tolerances: Tolerances | None = None,
) -> PromotionDecision:
    tolerances = tolerances or Tolerances()
    names = sorted(set(candidate) | set(baseline))
    deltas = {n: _compare(n, candidate.get(n), baseline.get(n), tolerances) for n in names}
    reasons = [_reason(n, d) for n, d in deltas.items() if d.blocking]
    if not candidate:
        reasons.insert(0, "the candidate has no metrics")
    if reasons:
        return PromotionDecision(promote=False, deltas=deltas, reasons=tuple(reasons))
    if not baseline:
        note = "no baseline metrics: nothing to regress against"
    else:
        gated = sum(d.tolerance is not None and d.delta is not None for d in deltas.values())
        note = f"{gated} gated metrics within tolerance"
    return PromotionDecision(promote=True, deltas=deltas, reasons=(note,))


def _num(x: float | None, signed: bool = False) -> str:
    return "" if x is None else f"{x:+.4g}" if signed else f"{x:.4g}"


def to_markdown(decision: PromotionDecision, *, all_rows: bool = False) -> str:
    verdict = "PROMOTE" if decision.promote else "REJECT"
    lines = [f"**{verdict}**", "", *(f"- {r}" for r in decision.reasons), ""]
    lines += [
        "| metric | baseline | candidate | delta | better | tolerance | status |",
        "|---|---|---|---|---|---|---|",
    ]
    hidden = 0
    for name, d in decision.deltas.items():
        if d.status == "unchanged" and not all_rows:
            hidden += 1
            continue
        flag = " (blocking)" if d.blocking else ""
        lines.append(
            f"| {name} | {_num(d.baseline)} | {_num(d.candidate)} | {_num(d.delta, True)} "
            f"| {d.direction or ''} | {_num(d.tolerance)} | {d.status}{flag} |"
        )
    if hidden:
        lines += ["", f"{hidden} unchanged metrics not shown."]
    return "\n".join(lines) + "\n"
