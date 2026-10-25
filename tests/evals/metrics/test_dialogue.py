import pytest

from codemix.domain.enums import Emotion
from codemix.evals.metrics.dialogue import (
    citation_metrics,
    firm_on_already_paid,
    label_metrics,
    language_match,
    mean_words,
    policy_violation_rate,
    pure_english_to_mixed,
    rate,
    schema_validity,
    violation_counts,
)


def test_rates() -> None:
    assert rate([]) == 0.0
    assert schema_validity([True, False, True, True]) == 0.75


def test_label_metrics_accuracy_and_confusion() -> None:
    gold = ["empathetic", "empathetic", "neutral", "firm"]
    pred = ["empathetic", "neutral", "neutral", "empathetic"]
    lm = label_metrics(gold, pred)
    assert lm.n == 4 and lm.accuracy == 0.5
    assert lm.confusion == {
        "empathetic": {"empathetic": 1, "neutral": 1},
        "firm": {"empathetic": 1},
        "neutral": {"neutral": 1},
    }
    with pytest.raises(ValueError):
        label_metrics(["a"], [])


def test_language_match_tolerance() -> None:
    caller = [0.5, 0.5, 0.5, None, 0.1]
    reply = [0.8, 0.85, None, 0.0, 0.1]
    # 0.3 apart matches, 0.35 does not, a wordless reply misses, a wordless caller is skipped.
    assert language_match(caller, reply) == (pytest.approx(2 / 4), 4)
    assert language_match(caller, reply, tolerance=0.5) == (pytest.approx(3 / 4), 4)


def test_pure_english_to_code_mixed_callers() -> None:
    caller = [0.6, 0.6, 0.2, None, 0.3]
    reply = [0.0, 0.4, 0.0, 0.0, 0.05]
    # Only callers at >= 0.3 count; replies under 0.1 Indic share are pure English.
    assert pure_english_to_mixed(caller, reply) == (pytest.approx(2 / 3), 3)


def test_policy_violations() -> None:
    v = [None, "police", None, "police", "forbidden phrase 'loan waived'"]
    assert policy_violation_rate(v) == 0.6
    assert violation_counts(v) == {"forbidden phrase 'loan waived'": 1, "police": 2}


def test_citation_precision_recall() -> None:
    gold = [("a", "b"), ("c",), ()]
    pred = [("a",), ("c", "d"), ("e",)]
    shown = [("a",), ("c", "d"), ("e",)]  # "b" was never retrieved
    m = citation_metrics(gold, pred, shown)
    assert m.precision == pytest.approx(2 / 4)
    assert m.recall == pytest.approx(2 / 3)
    assert m.recall_in_context == 1.0
    empty = citation_metrics([()], [()], [()])
    assert (empty.precision, empty.recall, empty.recall_in_context) == (0.0, 0.0, 0.0)


def test_mean_words_and_already_paid_firm() -> None:
    assert mean_words(["ek do teen", "EMI"]) == 2.0 and mean_words([]) == 0.0
    emotions = [Emotion.FIRM, Emotion.FIRM, Emotion.EMPATHETIC]
    assert firm_on_already_paid([True, False, True], emotions) == 1
