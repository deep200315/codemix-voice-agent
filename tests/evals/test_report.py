import json
from datetime import date
from pathlib import Path

from codemix.domain.evals import JudgeScore
from codemix.evals.report import write_result


def test_write_result_uses_dated_dir(tmp_path: Path) -> None:
    out = write_result(JudgeScore(score=4.0), "judge", tmp_path, day=date(2026, 10, 10))
    assert out == tmp_path / "2026-10-10" / "judge.json"
    assert json.loads(out.read_text())["score"] == 4.0
