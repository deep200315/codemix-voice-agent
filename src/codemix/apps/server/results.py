"""Eval results for GET /v1/results: the newest `results/<date>/<name>.json` per name, as is."""

import json
import logging
from datetime import date
from pathlib import Path

from codemix.apps.server.schemas import ResultEntry

log = logging.getLogger(__name__)


def result_days(results_dir: Path) -> list[tuple[date, Path]]:
    """The dated result folders, oldest first; `live/`, `raw/` and stray files are not results."""
    days = []
    for folder in results_dir.iterdir() if results_dir.is_dir() else []:
        try:
            days.append((date.fromisoformat(folder.name), folder))
        except ValueError:
            continue
    return sorted(days)


def latest_results(results_dir: str | Path) -> list[ResultEntry]:
    """One entry per result name from the newest day that has it, by name; unreadable files skip."""
    entries: dict[str, ResultEntry] = {}
    for day, folder in result_days(Path(results_dir)):  # oldest first, so a newer day wins
        for path in sorted(folder.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                log.warning("skipping result %s: %s", path, e)
                continue
            entries[path.stem] = ResultEntry(
                name=path.stem,
                date=day,
                kind=path.stem.split("_", 1)[0],
                path=path.as_posix(),
                data=data,
            )
    return [entries[name] for name in sorted(entries)]
