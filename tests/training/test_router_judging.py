import json
from collections.abc import Callable
from pathlib import Path

import pytest

from codemix.domain.router_pairs import JudgeJob, JudgeScore, RouterPair
from codemix.training.model_jsonl import read_models, write_models
from codemix.training.router_judging import (
    ScoreIngestError,
    export_jobs,
    ingest_scores,
    read_key,
)
from codemix.training.router_labels import RUBRIC

MakePairs = Callable[..., list[RouterPair]]


def _judge(jobs_dir: Path, scores_dir: Path) -> list[Path]:
    """A judge that likes the large replies ('L...') better: 4.5 vs 2.0."""
    out = []
    for path in sorted(jobs_dir.glob("jobs_*.jsonl")):
        scores = [
            JudgeScore(
                job_id=job.job_id,
                score_a=4.5 if job.a.text.startswith("L") else 2.0,
                score_b=4.5 if job.b.text.startswith("L") else 2.0,
            )
            for job in read_models(path, JudgeJob)
        ]
        out.append(write_models(scores, scores_dir / path.name.replace("jobs", "scores")))
    return out


def test_blinding_is_balanced_and_the_key_stays_out_of_the_jobs(
    tmp_path: Path, make_pairs: MakePairs
) -> None:
    pairs = make_pairs(40)
    paths = export_jobs(pairs, tmp_path / "jobs", n_files=4, seed=7)

    assert [p.name for p in paths] == [f"jobs_{i:02d}.jsonl" for i in range(4)]
    jobs = [job for p in paths for job in read_models(p, JudgeJob)]
    assert len(jobs) == 40 and len({j.job_id for j in jobs}) == 40
    assert all(len(read_models(p, JudgeJob)) == 10 for p in paths)
    key = read_key(tmp_path / "jobs" / "key.json")
    assert set(key) == {p.id for p in pairs}
    assert list(key.values()).count("A") == 20  # half the jobs show the small reply as A
    small_a = [j for j in jobs if j.a.text.startswith("S")]
    assert {j.job_id for j in small_a} == {i for i, slot in key.items() if slot == "A"}
    for line in paths[0].read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) == {"job_id", "history", "context", "a", "b"}
    assert jobs[0].context[0].id == "late_fees#1"
    rubric = (tmp_path / "jobs" / "RUBRIC.md").read_text(encoding="utf-8")
    assert RUBRIC in rubric and "**1**" in rubric and '"score_a"' in rubric
    assert "small" not in rubric.lower() and "large" not in rubric.lower()  # blind too

    export_jobs(pairs, tmp_path / "same", n_files=4, seed=7)
    assert read_key(tmp_path / "same" / "key.json") == key  # seeded
    export_jobs(pairs, tmp_path / "other", n_files=4, seed=8)
    assert read_key(tmp_path / "other" / "key.json") != key


def test_scores_round_trip_into_router_labels(tmp_path: Path, make_pairs: MakePairs) -> None:
    pairs = make_pairs(12)
    export_jobs(pairs, tmp_path / "jobs", n_files=3, seed=1)
    score_files = _judge(tmp_path / "jobs", tmp_path / "scores")

    labels = ingest_scores(pairs, read_key(tmp_path / "jobs" / "key.json"), score_files)

    assert [r.id for r in labels] == [p.id for p in pairs]  # pair order, not job order
    assert {(r.small_score, r.large_score) for r in labels} == {(2.0, 4.5)}
    assert [r.features for r in labels] == [p.features for p in pairs]
    assert [r.call_id for r in labels] == [p.call_id for p in pairs]
    assert all(r.prefers_large(1.0) for r in labels)


def test_a_missing_score_is_reported(tmp_path: Path, make_pairs: MakePairs) -> None:
    pairs = make_pairs(8)
    export_jobs(pairs, tmp_path / "jobs", n_files=2, seed=0)
    files = _judge(tmp_path / "jobs", tmp_path / "scores")
    lines = files[0].read_text(encoding="utf-8").splitlines()
    files[0].write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    dropped = json.loads(lines[0])["job_id"]
    key = read_key(tmp_path / "jobs" / "key.json")

    with pytest.raises(ScoreIngestError, match="1 missing") as err:
        ingest_scores(pairs, key, files)
    assert err.value.missing == [dropped]

    labels = ingest_scores(pairs, key, files, allow_missing=True)
    assert len(labels) == 7 and dropped not in {r.id for r in labels}


def test_duplicate_and_unknown_jobs_are_reported(tmp_path: Path, make_pairs: MakePairs) -> None:
    pairs = make_pairs(4)
    export_jobs(pairs, tmp_path / "jobs", n_files=1, seed=0)
    [scores] = _judge(tmp_path / "jobs", tmp_path / "scores")
    first = scores.read_text(encoding="utf-8").splitlines()[0]
    stray = JudgeScore(job_id="nope#2", score_a=3, score_b=3).model_dump_json()
    extra = write_models([], tmp_path / "scores" / "extra.jsonl")
    extra.write_text(f"{first}\n{stray}\n", encoding="utf-8")

    with pytest.raises(ScoreIngestError) as err:
        ingest_scores(pairs, read_key(tmp_path / "jobs" / "key.json"), [scores, extra])
    assert err.value.duplicates == [json.loads(first)["job_id"]]
    assert err.value.unknown == ["nope#2"] and err.value.missing == []


def test_an_out_of_range_score_fails(tmp_path: Path, make_pairs: MakePairs) -> None:
    pairs = make_pairs(2)
    export_jobs(pairs, tmp_path / "jobs", n_files=1, seed=0)
    bad = tmp_path / "scores_00.jsonl"
    bad.write_text(
        json.dumps({"job_id": pairs[0].id, "score_a": 4, "score_b": 3})
        + "\n"
        + json.dumps({"job_id": pairs[1].id, "score_a": 6, "score_b": 3})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"scores_00\.jsonl:2"):
        ingest_scores(pairs, read_key(tmp_path / "jobs" / "key.json"), [bad])


def test_a_new_key_never_silently_replaces_an_old_one(
    tmp_path: Path, make_pairs: MakePairs
) -> None:
    pairs = make_pairs(6)
    export_jobs(pairs, tmp_path / "jobs", seed=0)
    export_jobs(pairs, tmp_path / "jobs", seed=0)  # same key: fine
    with pytest.raises(ValueError, match="different A/B key"):
        export_jobs(pairs, tmp_path / "jobs", seed=1)
    export_jobs(pairs, tmp_path / "jobs", seed=1, force=True)
    assert read_key(tmp_path / "jobs" / "key.json") != {}
