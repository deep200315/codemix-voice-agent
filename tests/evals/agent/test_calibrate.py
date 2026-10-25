import json
from pathlib import Path

import pytest

from codemix.domain.evals import JudgeScore
from codemix.evals.agent.calibrate import calibrate, cohens_kappa


def test_kappa_matches_a_hand_computed_case() -> None:
    # 50 items: both yes 20, A yes / B no 5, A no / B yes 10, both no 15.
    # p_o = 35/50 = 0.70; p_e = 0.5*0.6 + 0.5*0.4 = 0.50; κ = (0.70-0.50)/(1-0.50) = 0.40.
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)


def test_kappa_edge_cases() -> None:
    assert cohens_kappa([1, 2, 3], [1, 2, 3]) == 1.0
    assert cohens_kappa(["x"] * 4, ["x"] * 4) == 1.0  # one shared label
    assert cohens_kappa([True, False, True, False], [False, True, False, True]) == -1.0
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    with pytest.raises(ValueError, match="lengths differ"):
        cohens_kappa([1], [1, 2])
    with pytest.raises(ValueError, match="at least one"):
        cohens_kappa([], [])


class TableJudge:
    """Judge scores looked up by the rubric text."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def score(self, rubric: str, conversation: object) -> JudgeScore:
        return JudgeScore(score=self.scores[rubric], model="judge-m", prompt_version="v1")


def write_labels(path: Path, labels: list[tuple[str, float | None]]) -> Path:
    rows = [
        {
            "id": f"c{i}",
            "rubric": rubric,
            "turns": [{"speaker": "user", "text": "hi"}],
            "label": lab,
        }
        for i, (rubric, lab) in enumerate(labels)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_calibrate_gates_on_kappa(tmp_path: Path) -> None:
    labels = write_labels(
        tmp_path / "labels.jsonl",
        [("r1", 5.0), ("r2", 4.0), ("r3", 2.0), ("r4", 1.0), ("r5", None)],
    )
    agree = calibrate(TableJudge({"r1": 5, "r2": 4, "r3": 1, "r4": 2}), labels)
    assert (agree.n, agree.kappa, agree.agreement, agree.gate) == (4, 1.0, 1.0, True)
    assert agree.min_kappa == 0.6  # AppSettings.judge.min_kappa
    assert (agree.judge_model, agree.prompt_version) == ("judge-m", "v1")

    disagree = calibrate(TableJudge({"r1": 5, "r2": 2, "r3": 4, "r4": 2}), labels)
    assert disagree.kappa == 0.0 and not disagree.gate
    assert calibrate(TableJudge({"r1": 5, "r2": 2, "r3": 4, "r4": 2}), labels, min_kappa=-1).gate


def test_calibrate_needs_labels(tmp_path: Path) -> None:
    labels = write_labels(tmp_path / "labels.jsonl", [("r1", None)])
    with pytest.raises(ValueError, match="no labelled rows"):
        calibrate(TableJudge({}), labels)
