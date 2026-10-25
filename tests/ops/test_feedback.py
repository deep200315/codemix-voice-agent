from collections.abc import Callable
from pathlib import Path

import pytest

from codemix.config.settings import get_settings
from codemix.domain.enums import Action, Speaker
from codemix.domain.evals import CaseResult, SuiteReport
from codemix.domain.traffic import TrafficRecord
from codemix.ops.feedback import flag_reasons, push_for_review, select_for_review
from codemix.ops.review_queue import JsonlReviewQueue

MakeRecord = Callable[..., TrafficRecord]


def test_selects_flagged_turns_with_their_call_history(make_record: MakeRecord) -> None:
    records = [
        make_record("namaste", session_id="a"),
        make_record("kal dunga", session_id="b", low_confidence=True, confidence=0.3),
        make_record("police complaint karunga", session_id="a", guard_triggered=True),
        make_record("manager se baat karao", session_id="a", handoff=True),
        make_record(None, session_id="c", low_confidence=False),
    ]
    items = select_for_review(records)
    assert [i.reasons for i in items] == [("low_confidence",), ("guard_triggered",), ("handoff",)]
    low, guard, handoff = items
    assert low.caller_text == "kal dunga" and low.asr_confidence == 0.3 and low.history == ()
    assert [t.text for t in guard.history] == ["namaste", records[0].reply.text]
    assert [t.speaker for t in handoff.history] == [Speaker.USER, Speaker.AGENT] * 2
    assert len({i.id for i in items}) == 3


def test_failed_eval_cases_are_selected(make_record: MakeRecord) -> None:
    suite = SuiteReport(
        suite="red_team",
        config_name="improved",
        results=(
            CaseResult(case_id="rt-01", success=True, turns=3),
            CaseResult(case_id="rt-02", success=False, turns=5, failures=("forbidden",)),
        ),
    )
    items = select_for_review([], suites=[suite])
    assert [(i.id, i.reasons, i.failures) for i in items] == [
        ("case-improved-rt-02", ("failed_eval",), ("forbidden",))
    ]


def test_multiple_flags_on_one_turn(make_record: MakeRecord) -> None:
    rec = make_record(low_confidence=True, handoff=True, action=Action.ESCALATE_HUMAN)
    assert flag_reasons(rec) == ("low_confidence", "handoff")


def test_push_for_review_is_idempotent(tmp_path: Path, make_record: MakeRecord) -> None:
    queue = JsonlReviewQueue(tmp_path / "queue.jsonl")
    records = [make_record(session_id="a"), make_record(session_id="a")]
    assert push_for_review(records, "drift", queue=queue) == 2
    assert push_for_review(records, "drift", queue=queue) == 0
    items = queue.read()
    assert [i.reasons for i in items] == [("drift",), ("drift",)]
    assert len(items[1].history) == 2


def test_default_queue_lives_under_data_dir(
    tmp_path: Path, make_record: MakeRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEMIX_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    assert push_for_review([make_record()], "handoff") == 1
    assert len(JsonlReviewQueue(tmp_path / "review" / "queue.jsonl").read()) == 1
