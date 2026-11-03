"""The hand-written delivery retrieval set: every gold chunk exists and every mix is labelled."""

from collections import Counter
from pathlib import Path

from codemix.components.rag.chunker import chunk_kb
from codemix.evals.stage.rag import read_queries
from codemix.text.script import Script, script_mix


def _paths(repo_root: Path) -> tuple[Path, Path]:
    scenario = repo_root / "scenarios" / "delivery"
    return scenario / "kb", scenario / "eval" / "rag_queries.jsonl"


def test_every_gold_id_exists_and_every_doc_is_asked_about(repo_root: Path) -> None:
    kb, queries_path = _paths(repo_root)
    chunks = chunk_kb(kb)
    ids = {c.id for c in chunks}
    queries = read_queries(queries_path)
    assert {(q.id, g) for q in queries for g in q.gold if g not in ids} == set()
    docs = {c.id.split("#")[0] for c in chunks}
    assert {g.split("#")[0] for q in queries for g in q.gold} == docs
    assert len(docs) >= 10


def test_about_eighty_queries_in_five_mixes(repo_root: Path) -> None:
    queries = read_queries(_paths(repo_root)[1])
    assert 100 <= len(queries) <= 120
    counts = Counter(q.mix for q in queries)
    assert set(counts) == {
        "hinglish",
        "devanagari",
        "tenglish",
        "telugu",
        "tanglish",
        "tamil",
        "english",
    }
    assert min(counts.values()) >= 10


def test_mix_labels_match_the_script(repo_root: Path) -> None:
    for q in read_queries(_paths(repo_root)[1]):
        shares = script_mix(q.query)
        deva = shares.get(Script.DEVANAGARI, 0.0)
        telugu = shares.get(Script.TELUGU, 0.0)
        assert (deva >= 0.5) if q.mix == "devanagari" else (deva == 0.0), q
        assert (telugu >= 0.5) if q.mix == "telugu" else (telugu == 0.0), q
        tamil = shares.get(Script.TAMIL, 0.0)
        assert (tamil >= 0.5) if q.mix == "tamil" else (tamil == 0.0), q
