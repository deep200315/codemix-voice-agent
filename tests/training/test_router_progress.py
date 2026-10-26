from datetime import UTC, datetime
from pathlib import Path

import pytest

from codemix.domain.reply import AgentReply
from codemix.domain.router_pairs import PairRunMeta, SideReply
from codemix.training.router_progress import PairProgressLog


def _meta(total: int = 3, **kw: str) -> PairRunMeta:
    fields = {"small": "qwen3b + lora", "large": "qwen7b", "rows_path": "test.jsonl"}
    return PairRunMeta(
        **(fields | kw), retriever="faiss", k=6, total=total, started_at=datetime.now(UTC)
    )


def _reply(rid: str) -> SideReply:
    return SideReply(id=rid, side="small", reply=AgentReply(text="Ji."), schema_ok=True, ms=5.0)


def test_resume_keeps_logged_replies_and_drops_a_torn_tail(tmp_path: Path) -> None:
    log = PairProgressLog(tmp_path / "pairs.progress.jsonl")
    assert log.resume(_meta()) == []  # no log yet: starts one
    log.append(_reply("d0#2"))
    with log.path.open("a", encoding="utf-8") as f:
        f.write('{"id": "d1#2", "side": "sm')  # the process died mid-write

    assert [r.id for r in log.read()[1]] == ["d0#2"]
    assert [r.id for r in log.resume(_meta(total=10))] == ["d0#2"]  # a bigger run may resume
    log.append(_reply("d1#2"))
    meta, rows = log.read()
    assert meta is not None and meta.total == 10 and [r.id for r in rows] == ["d0#2", "d1#2"]


def test_a_different_run_cannot_resume(tmp_path: Path) -> None:
    log = PairProgressLog(tmp_path / "pairs.progress.jsonl")
    log.start(_meta())
    with pytest.raises(ValueError, match="different run"):
        log.resume(_meta(large="llama-8b"))
