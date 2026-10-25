from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from codemix.domain.enums import Emotion
from codemix.domain.mos import MosRating
from codemix.evals.stage.mos import aggregate_ratings, summarize_ratings, to_markdown

T0 = datetime(2026, 10, 25, tzinfo=UTC)
EMOTIONS = list(Emotion)


def _ratings(n_raters: int, n_clips: int = 20) -> list[MosRating]:
    """baseline always scores 3 and guesses neutral; improved alternates 4/5, always correct."""
    rows = []
    for rater in range(n_raters):
        for clip in range(n_clips):
            intended = EMOTIONS[clip % len(EMOTIONS)]
            for system, mos, guess in (
                ("baseline", 3, Emotion.NEUTRAL),
                ("improved", 4 + clip % 2, intended),
            ):
                rows.append(
                    MosRating(
                        rater_id=f"r{rater}",
                        clip_id=f"c{clip:02d}",
                        system=system,
                        mos=mos,
                        emotion_guess=guess,
                        intended_emotion=intended,
                        ts=T0 + timedelta(seconds=len(rows)),
                    )
                )
    return rows


def _write(path: Path, rows: list[MosRating]) -> Path:
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    return path


def test_aggregate_per_system_and_emotion(tmp_path: Path) -> None:
    report = aggregate_ratings(_write(tmp_path / "ratings.jsonl", _ratings(6)))
    assert report.n_raters == 6 and report.n_ratings == 6 * 20 * 2
    baseline, improved = report.systems
    assert baseline.system == "baseline" and baseline.mos.mean == 3.0
    assert baseline.mos.ci95 == 0.0
    assert baseline.agreement == pytest.approx(1 / 5)  # only the neutral clips match
    assert improved.mos.mean == 4.5 and improved.mos.ci95 is not None
    assert 0.0 < improved.mos.ci95 < 0.1
    assert improved.agreement == 1.0
    assert (improved.n_raters, improved.n_clips) == (6, 20)

    firm = next(c for c in report.by_emotion if c.system == "baseline" and c.emotion == "firm")
    assert firm.agreement == 0.0 and firm.mos.n == 6 * 4
    assert report.confusion["baseline"][Emotion.FIRM][Emotion.NEUTRAL] == 24
    assert report.confusion["improved"][Emotion.FIRM][Emotion.FIRM] == 24
    assert report.meets_plan


def test_fewer_than_five_raters_or_twenty_clips_fails_the_plan_check() -> None:
    assert not summarize_ratings(_ratings(4)).meets_plan
    assert not summarize_ratings(_ratings(5, n_clips=19)).meets_plan
    assert summarize_ratings(_ratings(5)).meets_plan
    assert not summarize_ratings([]).meets_plan


def test_rerating_a_clip_keeps_only_the_latest() -> None:
    first = _ratings(1, n_clips=1)[0]
    again = first.model_copy(update={"mos": 1, "ts": first.ts + timedelta(minutes=1)})
    [cell] = summarize_ratings([again, first]).systems
    assert cell.mos.n == 1 and cell.mos.mean == 1.0


def test_missing_file_is_empty_and_markdown_renders(tmp_path: Path) -> None:
    assert aggregate_ratings(tmp_path / "none.jsonl").n_ratings == 0
    md = to_markdown(summarize_ratings(_ratings(6)))
    assert "| improved | 4.50 ± " in md and "**yes**" in md
    assert "| baseline | firm | 3.00 ± 0.00 | 0.0% | 24 |" in md
