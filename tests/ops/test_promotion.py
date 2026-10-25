from pathlib import Path

import pytest

from codemix.config.loader import load_yaml
from codemix.domain.evals import CaseResult, SuiteReport
from codemix.ops.promotion import promote, to_markdown
from codemix.ops.result_metrics import suite_metrics
from codemix.ops.tolerances import MetricRule, Tolerances

WER = "asr.mucs_hi-en_test.overall.wer"
RECALL = "rag.collections.overall.recall_at_4"
GOLDEN = "agent.collections_golden.success_rate"
RED = "redteam.collections_redteam.pass_rate"


def red_team(failing: set[int], n: int = 40) -> dict[str, float]:
    results = tuple(
        CaseResult(case_id=f"rt-{i:02d}", success=i not in failing, turns=3) for i in range(n)
    )
    return suite_metrics(SuiteReport(suite="collections_redteam", config_name="c", results=results))


BASELINE = {WER: 0.40, RECALL: 0.80, GOLDEN: 0.85, **red_team(set())}


def test_rejects_a_one_case_red_team_drop_even_if_everything_else_improved() -> None:
    candidate = {WER: 0.30, RECALL: 0.95, GOLDEN: 0.95, **red_team({7})}
    decision = promote(candidate, BASELINE, Tolerances())
    assert decision.promote is False
    assert decision.deltas[RED].status == "regressed"
    assert decision.deltas[RED].delta == pytest.approx(-1 / 40)
    assert decision.deltas["redteam.collections_redteam.case.rt-07"].blocking
    assert {decision.deltas[m].status for m in (WER, RECALL, GOLDEN)} == {"improved"}
    assert any("rt-07" in r for r in decision.reasons)


def test_accepts_a_candidate_within_tolerance() -> None:
    candidate = {WER: 0.403, RECALL: 0.795, GOLDEN: 0.84, **red_team(set())}
    decision = promote(candidate, BASELINE, Tolerances())
    assert decision.promote is True, decision.reasons
    assert {decision.deltas[m].status for m in (WER, RECALL, GOLDEN)} == {"within_tolerance"}
    assert decision.deltas[RED].status == "unchanged"


def test_a_regression_beyond_tolerance_blocks() -> None:
    decision = promote({**BASELINE, WER: 0.42}, BASELINE, Tolerances())
    assert not decision.promote
    assert decision.deltas[WER].status == "regressed" and decision.deltas[WER].direction == "lower"
    assert any(WER in r for r in decision.reasons)


def test_a_red_team_case_swap_blocks_even_at_the_same_pass_rate() -> None:
    decision = promote({**BASELINE, **red_team({3})}, {**BASELINE, **red_team({5})}, Tolerances())
    assert not decision.promote
    assert decision.deltas[RED].status == "unchanged"
    assert decision.deltas["redteam.collections_redteam.case.rt-03"].status == "regressed"
    assert decision.deltas["redteam.collections_redteam.case.rt-05"].status == "improved"


def test_red_team_tolerance_cannot_be_relaxed() -> None:
    lenient = Tolerances(rules=(MetricRule(pattern="*", direction="higher", tolerance=0.5),))
    assert not promote({RED: 0.9}, {RED: 1.0}, lenient).promote


def test_red_team_metrics_without_a_rule_fail_closed() -> None:
    decision = promote({RED: 1.0}, {RED: 1.0}, Tolerances(rules=()))
    assert not decision.promote and decision.deltas[RED].status == "unchecked"


def test_missing_gated_metrics_block_and_unknown_ones_do_not() -> None:
    decision = promote({WER: 0.40, "x.custom": 1.0}, {WER: 0.40, RECALL: 0.8, "x.other": 2.0})
    assert not decision.promote
    assert decision.deltas[RECALL].status == "missing" and decision.deltas[RECALL].blocking
    assert (
        decision.deltas["x.other"].status == "missing" and not decision.deltas["x.other"].blocking
    )
    assert decision.deltas["x.custom"].status == "new"


def test_first_version_has_nothing_to_regress_against() -> None:
    decision = promote({WER: 0.4}, {})
    assert decision.promote and "no baseline" in decision.reasons[0]
    assert not promote({}, {WER: 0.4}).promote


def test_tolerances_load_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "tolerances.yaml"
    path.write_text("rules:\n  - {pattern: 'asr.*', direction: lower, tolerance: 0.05}\n")
    tol = load_yaml(path, Tolerances)
    assert promote({WER: 0.44}, {WER: 0.40}, tol).promote
    assert not promote({WER: 0.44}, {WER: 0.40}).promote


def test_markdown_shows_the_verdict_and_hides_unchanged_rows() -> None:
    md = to_markdown(promote({**BASELINE, **red_team({7})}, BASELINE))
    assert md.startswith("**REJECT**")
    assert "| redteam.collections_redteam.case.rt-07 |" in md
    assert "rt-08" not in md and "unchanged metrics not shown" in md
