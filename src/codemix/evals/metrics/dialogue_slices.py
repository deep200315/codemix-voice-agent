"""Aggregates scored dialogue rows into `DialogueMetrics`, overall and per slice."""

from collections.abc import Callable, Sequence

from codemix.domain.dialogue_eval import DialogueMetrics, DialogueRowResult
from codemix.evals.metrics import dialogue as m
from codemix.evals.metrics.latency import stats


def aggregate(rows: Sequence[DialogueRowResult]) -> DialogueMetrics:
    caller = [r.caller_indic_share for r in rows]
    reply = [r.reply_indic_share for r in rows]
    match, n_scored = m.language_match(caller, reply)
    english, n_mixed = m.pure_english_to_mixed(caller, reply)
    violations = [r.policy_violation for r in rows]
    return DialogueMetrics(
        n_rows=len(rows),
        schema_validity=m.schema_validity([r.schema_ok for r in rows]),
        emotion=m.label_metrics(
            [r.gold.emotion.value for r in rows], [r.pred.emotion.value for r in rows]
        ),
        action=m.label_metrics(
            [r.gold.action.value for r in rows], [r.pred.action.value for r in rows]
        ),
        language_match=match,
        n_language_scored=n_scored,
        pure_english_to_mixed=english,
        n_mixed_callers=n_mixed,
        policy_violation_rate=m.policy_violation_rate(violations),
        policy_violations=m.violation_counts(violations),
        citations=m.citation_metrics(
            [r.gold.citations for r in rows],
            [r.pred.citations for r in rows],
            [r.context_ids for r in rows],
        ),
        mean_reply_words=m.mean_words([r.pred.text for r in rows]),
        gold_mean_reply_words=m.mean_words([r.gold.text for r in rows]),
        already_paid_firm=m.firm_on_already_paid(
            [r.already_paid for r in rows], [r.pred.emotion for r in rows]
        ),
        n_already_paid=sum(r.already_paid for r in rows),
        llm_latency=stats([r.llm_ms for r in rows if not r.cold]),
    )


def by_slice(
    rows: Sequence[DialogueRowResult], key: Callable[[DialogueRowResult], str]
) -> dict[str, DialogueMetrics]:
    groups: dict[str, list[DialogueRowResult]] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    return {name: aggregate(group) for name, group in sorted(groups.items())}
