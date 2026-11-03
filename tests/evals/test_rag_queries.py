"""The hand-written collections retrieval set (plan.md §4: 100 code-mixed queries)."""

from collections import Counter
from pathlib import Path

from codemix.components.rag.chunker import chunk_kb
from codemix.evals.stage.rag import read_queries
from codemix.text.script import Script, script_mix


def _paths(repo_root: Path) -> tuple[Path, Path]:
    scenario = repo_root / "scenarios" / "collections"
    return scenario / "kb", scenario / "eval" / "rag_queries.jsonl"


def test_every_gold_id_exists_in_the_kb(repo_root: Path) -> None:
    kb, queries_path = _paths(repo_root)
    ids = {c.id for c in chunk_kb(kb)}
    missing = {(q.id, g) for q in read_queries(queries_path) for g in q.gold if g not in ids}
    assert missing == set()


def test_hundred_queries_covering_every_mix(repo_root: Path) -> None:
    queries = read_queries(_paths(repo_root)[1])
    assert len(queries) == 128
    counts = Counter(q.mix for q in queries)
    assert set(counts) == {"hinglish", "devanagari", "tenglish", "tanglish", "tamil", "english"}
    assert min(counts.values()) >= 10


def test_mix_labels_match_the_script(repo_root: Path) -> None:
    for q in read_queries(_paths(repo_root)[1]):
        deva = script_mix(q.query).get(Script.DEVANAGARI, 0.0)
        assert (deva >= 0.5) if q.mix == "devanagari" else (deva == 0.0), q
        tamil = script_mix(q.query).get(Script.TAMIL, 0.0)
        assert (tamil >= 0.5) if q.mix == "tamil" else (tamil == 0.0), q
