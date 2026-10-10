"""Writes eval results to results/YYYY-MM-DD/<name>.json (plan.md §4)."""

from datetime import date
from pathlib import Path

from pydantic import BaseModel


def write_result(
    result: BaseModel,
    name: str,
    results_dir: str | Path,
    *,
    day: date | None = None,
    raw: bool = False,
) -> Path:
    """`raw=True` goes to results/<date>/raw/ (gitignored: may contain dataset text)."""
    folder = Path(results_dir) / (day or date.today()).isoformat()
    out = (folder / "raw" if raw else folder) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return out


def write_markdown(
    text: str, name: str, results_dir: str | Path, *, day: date | None = None
) -> Path:
    out = Path(results_dir) / (day or date.today()).isoformat() / f"{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
