import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.domain.enums import Speaker
from codemix.evals.agent.labelling import export_for_labelling, read_labels

Make = Callable[..., Any]


@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
def test_export_then_read_round_trips(
    tmp_path: Path, suffix: str, make_case: Make, make_conversation: Make
) -> None:
    conv = make_conversation("Ji, bataiye.", "Theek hai.", callers=["[silence]", "hello"])
    path = export_for_labelling([conv], tmp_path / f"labels{suffix}", cases=[make_case()])
    [row] = read_labels(path)
    assert row.id == "c1" and row.label is None
    assert "get a 2-week extension" in row.rubric
    assert [(t.speaker, t.text) for t in row.turns] == [
        (Speaker.USER, "[silence]"),
        (Speaker.AGENT, "Ji, bataiye."),
        (Speaker.USER, "hello"),
        (Speaker.AGENT, "Theek hai."),
    ]


def test_filled_in_csv_labels_are_read(tmp_path: Path, make_conversation: Make) -> None:
    path = export_for_labelling([make_conversation("Ji.")], tmp_path / "labels.csv")
    with path.open(encoding="utf-8", newline="") as f:
        [record] = list(csv.DictReader(f))
    record |= {"label": "4", "notes": "looks fine"}
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        writer.writeheader()
        writer.writerow(record)
    [row] = read_labels(path)
    assert (row.label, row.notes) == (4.0, "looks fine")
    assert "(unknown)" in row.rubric  # exported without its case


def test_bad_rows_report_their_line(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    ok = {"id": "a", "rubric": "r", "turns": [], "label": 3}
    path.write_text(json.dumps(ok) + "\n" + json.dumps({**ok, "label": 9}) + "\n", "utf-8")
    with pytest.raises(ValueError, match=r"labels\.jsonl:2: "):
        read_labels(path)
