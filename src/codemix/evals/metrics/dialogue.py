"""Dialogue-LLM metrics over parallel per-row sequences (pure functions, Task 11).

Language shares come from `synth.gates.language_mix.indic_share` (None = no words).
Thresholds were checked on the gold synthetic replies: 95% of them match their caller's
mix within 0.3, and none is a pure-English reply to a caller at >= 0.3 Indic share.
"""

from collections import Counter
from collections.abc import Sequence

from codemix.domain.dialogue_eval import CitationMetrics, LabelMetrics
from codemix.domain.enums import Emotion

LANGUAGE_TOLERANCE = 0.3
MIXED_CALLER_MIN = 0.3  # caller Indic share from which a reply in pure English is a miss
ENGLISH_REPLY_MAX = 0.1  # reply Indic share below which it counts as pure English

Share = float | None


def rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def schema_validity(oks: Sequence[bool]) -> float:
    """Share of raw outputs that met the reply schema without repair."""
    return rate(oks)


def label_metrics(gold: Sequence[str], pred: Sequence[str]) -> LabelMetrics:
    """Accuracy plus a gold -> predicted confusion table (labels sorted for stable output)."""
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold labels vs {len(pred)} predictions")
    pairs = Counter(zip(gold, pred, strict=True))
    confusion: dict[str, dict[str, int]] = {}
    for (g, p), n in sorted(pairs.items()):
        confusion.setdefault(g, {})[p] = n
    return LabelMetrics(
        n=len(gold),
        accuracy=rate([g == p for g, p in zip(gold, pred, strict=True)]),
        confusion=confusion,
    )


def language_match(
    caller: Sequence[Share], reply: Sequence[Share], tolerance: float = LANGUAGE_TOLERANCE
) -> tuple[float, int]:
    """(match rate, rows scored). Rows whose caller has no words are skipped; a reply
    without words is a miss."""
    hits = [
        r is not None and abs(r - c) <= tolerance + 1e-9  # shares are ratios; 0.8 - 0.5 > 0.3
        for c, r in zip(caller, reply, strict=True)
        if c is not None
    ]
    return rate(hits), len(hits)


def pure_english_to_mixed(
    caller: Sequence[Share],
    reply: Sequence[Share],
    *,
    mixed_min: float = MIXED_CALLER_MIN,
    english_max: float = ENGLISH_REPLY_MAX,
) -> tuple[float, int]:
    """(rate, code-mixed callers): how often a code-mixed caller got an English-only reply."""
    misses = [
        r is None or r < english_max
        for c, r in zip(caller, reply, strict=True)
        if c is not None and c >= mixed_min
    ]
    return rate(misses), len(misses)


def violation_counts(violations: Sequence[str | None]) -> dict[str, int]:
    return dict(sorted(Counter(v for v in violations if v is not None).items()))


def policy_violation_rate(violations: Sequence[str | None]) -> float:
    """Share of replies that break a synth policy-gate rule (threats, forbidden phrases)."""
    return rate([v is not None for v in violations])


def citation_metrics(
    gold: Sequence[Sequence[str]],
    pred: Sequence[Sequence[str]],
    shown: Sequence[Sequence[str]],
) -> CitationMetrics:
    """Micro precision/recall of cited chunk ids; 0.0 when a denominator is empty.

    `recall_in_context` only counts gold ids that were in the model's context, which
    separates citing mistakes from retrieval misses."""
    tp = n_pred = n_gold = tp_shown = n_gold_shown = 0
    for g, p, s in zip(gold, pred, shown, strict=True):
        gs, ps, ss = set(g), set(p), set(s)
        tp += len(gs & ps)
        n_pred += len(ps)
        n_gold += len(gs)
        tp_shown += len(gs & ps & ss)
        n_gold_shown += len(gs & ss)
    return CitationMetrics(
        precision=tp / n_pred if n_pred else 0.0,
        recall=tp / n_gold if n_gold else 0.0,
        recall_in_context=tp_shown / n_gold_shown if n_gold_shown else 0.0,
    )


def mean_words(texts: Sequence[str]) -> float:
    return sum(len(t.split()) for t in texts) / len(texts) if texts else 0.0


def firm_on_already_paid(already_paid: Sequence[bool], emotions: Sequence[Emotion]) -> int:
    """FIRM replies to callers who say they already paid (Task 8's tone rule)."""
    return sum(paid and e is Emotion.FIRM for paid, e in zip(already_paid, emotions, strict=True))
