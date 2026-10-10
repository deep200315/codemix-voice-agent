"""Read/write synthetic rows as JSONL. Unreadable lines become UnparsedRow, never a crash."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from codemix.domain.synth import Candidate, SynthRow, UnparsedRow

_ADAPTER: TypeAdapter[SynthRow | UnparsedRow] = TypeAdapter(Candidate)


def write_jsonl(rows: Iterable[SynthRow | UnparsedRow], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")
    return path


def parse_line(line: str, *, scenario: str = "unknown") -> SynthRow | UnparsedRow:
    """A SynthRow (lines without a `kind` are taken to be rows), else an UnparsedRow."""
    data: Any = None
    try:
        data = json.loads(line)
        if isinstance(data, dict):
            data.setdefault("kind", "row")
        return _ADAPTER.validate_python(data)
    except json.JSONDecodeError as e:
        error = f"invalid JSON: {e.msg}"
    except ValidationError as e:
        first = e.errors()[0]
        error = f"{e.error_count()} errors, first at {first['loc']}: {first['msg']}"
    tid = data.get("template_id") if isinstance(data, dict) else None
    return UnparsedRow(
        template_id=tid if isinstance(tid, str) and tid else "unknown",
        scenario=scenario,
        raw=line,
        error=error,
    )


def read_jsonl(path: str | Path, *, scenario: str = "unknown") -> list[SynthRow | UnparsedRow]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [parse_line(line, scenario=scenario) for line in lines if line.strip()]
