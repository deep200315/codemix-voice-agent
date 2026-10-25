"""Conversation files for hand labelling (plan.md §7.4), as JSONL or CSV.

A person fills in `label` (1-5 task resolution, same scale as the judge) for at least 50
rows; `calibrate()` then measures the judge against them.
"""

import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import ValidationError

from codemix.domain.agent_eval import Conversation, LabelRow
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.evals import EvalCase
from codemix.evals.agent.rubrics import resolution_rubric

CSV_FIELDS = ("id", "rubric", "transcript", "label", "notes")
_PREFIX = {Speaker.USER: "caller: ", Speaker.AGENT: "agent: "}


def to_label_row(conversation: Conversation, case: EvalCase | None = None) -> LabelRow:
    return LabelRow(
        id=conversation.case_id, rubric=resolution_rubric(case), turns=conversation.turns()
    )


def _transcript(turns: Iterable[Turn]) -> str:
    return "\n".join(_PREFIX[t.speaker] + " ".join(t.text.split()) for t in turns)


def _parse_transcript(text: str) -> tuple[Turn, ...]:
    turns = []
    for line in text.splitlines():
        tag = next((p.strip() for p in _PREFIX.values() if line.startswith(p.strip())), None)
        if tag is None:
            raise ValueError(f"transcript line without 'caller:' / 'agent:': {line!r}")
        speaker = Speaker.USER if tag == "caller:" else Speaker.AGENT
        turns.append(Turn(speaker=speaker, text=line[len(tag) :].strip()))
    return tuple(turns)


def export_for_labelling(
    conversations: Sequence[Conversation],
    path: str | Path,
    *,
    cases: Iterable[EvalCase] = (),
) -> Path:
    """Write unlabelled rows (`.csv` or JSONL); `cases` supply each rubric's goal."""
    by_id = {c.id: c for c in cases}
    rows = [to_label_row(conv, by_id.get(conv.case_id)) for conv in conversations]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {"id": r.id, "rubric": r.rubric, "transcript": _transcript(r.turns)}
                    | {"label": "", "notes": ""}
                )
    else:
        path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    return path


def read_labels(path: str | Path) -> list[LabelRow]:
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
        raw = [
            {
                "id": rec["id"],
                "rubric": rec["rubric"],
                "turns": _parse_transcript(rec["transcript"]),
                "label": float(rec["label"]) if rec.get("label", "").strip() else None,
                "notes": rec.get("notes") or "",
            }
            for rec in records
        ]
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
        raw = [json.loads(line) for line in lines if line.strip()]
    rows = []
    for n, item in enumerate(raw, start=2 if path.suffix == ".csv" else 1):
        try:
            rows.append(LabelRow.model_validate(item))
        except ValidationError as e:
            raise ValueError(f"{path}:{n}: {e}") from e
    return rows
