"""Aggregate blind MOS / emotion-agreement ratings (plan.md §4, Task 12).

CIs treat every rating as one sample; raters and clips are not modelled as random effects,
which is the usual (slightly optimistic) MOS convention for small listening tests.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from codemix.domain.enums import Emotion
from codemix.domain.mos import MeanCI, MosCell, MosRating, MosReport
from codemix.evals.metrics.confidence import mean_ci95


def read_ratings(path: str | Path) -> list[MosRating]:
    """Every row of a ratings JSONL file; a missing file has no ratings yet."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [MosRating.model_validate_json(line) for line in lines if line.strip()]


def latest_ratings(ratings: Iterable[MosRating]) -> list[MosRating]:
    """One rating per (rater, system, clip): a re-rating replaces the earlier one."""
    latest: dict[tuple[str, str, str], MosRating] = {}
    for r in ratings:
        key = (r.rater_id, r.system, r.clip_id)
        if key not in latest or r.ts >= latest[key].ts:
            latest[key] = r
    return list(latest.values())


def _cell(system: str, emotion: Emotion | None, rows: Sequence[MosRating]) -> MosCell:
    return MosCell(
        system=system,
        emotion=emotion,
        mos=mean_ci95([r.mos for r in rows]),
        agreement=sum(r.emotion_guess is r.intended_emotion for r in rows) / len(rows),
        n_raters=len({r.rater_id for r in rows}),
        n_clips=len({r.clip_id for r in rows}),
    )


def _confusion(rows: Sequence[MosRating]) -> dict[Emotion, dict[Emotion, int]]:
    counts = Counter((r.intended_emotion, r.emotion_guess) for r in rows)
    intended = [e for e in Emotion if any(r.intended_emotion is e for r in rows)]
    return {i: {g: counts[(i, g)] for g in Emotion} for i in intended}


def summarize_ratings(
    ratings: Iterable[MosRating], *, created_at: datetime | None = None
) -> MosReport:
    rows = latest_ratings(ratings)
    by_system = {s: [r for r in rows if r.system == s] for s in sorted({r.system for r in rows})}
    by_emotion = [
        _cell(system, emotion, selected)
        for system, sys_rows in by_system.items()
        for emotion in Emotion
        if (selected := [r for r in sys_rows if r.intended_emotion is emotion])
    ]
    return MosReport(
        created_at=created_at or datetime.now(UTC),
        n_ratings=len(rows),
        n_raters=len({r.rater_id for r in rows}),
        systems=tuple(_cell(s, None, sys_rows) for s, sys_rows in by_system.items()),
        by_emotion=tuple(by_emotion),
        confusion={s: _confusion(sys_rows) for s, sys_rows in by_system.items()},
    )


def aggregate_ratings(path: str | Path) -> MosReport:
    """MOS ± 95% CI and emotion agreement per system and intended emotion."""
    return summarize_ratings(read_ratings(path))


def _fmt(ci: MeanCI) -> str:
    return f"{ci.mean:.2f} ± {ci.ci95:.2f}" if ci.ci95 is not None else f"{ci.mean:.2f}"


def to_markdown(report: MosReport) -> str:
    verdict = "yes" if report.meets_plan else "no"
    lines = [
        f"## TTS MOS (blind): {report.n_ratings} ratings from {report.n_raters} raters",
        "",
        f"Meets plan (≥{report.min_raters} raters × {report.min_clips} clips per system): "
        f"**{verdict}**. Chance-level emotion agreement is {1 / len(Emotion):.0%}.",
        "",
        "| system | MOS ± 95% CI | emotion agreement | raters | clips |",
        "|---|---|---|---|---|",
        *(
            f"| {c.system} | {_fmt(c.mos)} | {c.agreement:.1%} | {c.n_raters} | {c.n_clips} |"
            for c in report.systems
        ),
        "",
        "| system | intended emotion | MOS ± 95% CI | agreement | ratings |",
        "|---|---|---|---|---|",
        *(
            f"| {c.system} | {c.emotion} | {_fmt(c.mos)} | {c.agreement:.1%} | {c.mos.n} |"
            for c in report.by_emotion
        ),
    ]
    return "\n".join(lines) + "\n"
