from datetime import UTC, datetime
from pathlib import Path

from codemix.domain.dialogue_eval import DialogueRowResult, DialogueRunMeta
from codemix.domain.enums import Lang
from codemix.domain.reply import AgentReply
from codemix.evals.stage.dialogue_progress import DialogueProgressLog

NOW = datetime(2026, 10, 25, tzinfo=UTC)
META = DialogueRunMeta(
    config_name="c", model="m", rows_path="r", retriever="x", k=4, total=2, started_at=NOW
)


def _row(i: int) -> DialogueRowResult:
    reply = AgentReply(text="Ji")
    return DialogueRowResult(
        id=f"d{i}#2",
        template_id="t",
        dialogue_id=f"d{i}",
        lang=Lang.HI_EN,
        situation="s",
        caller_text="haan",
        gold=reply,
        pred=reply,
        schema_ok=True,
        finished_at=NOW,
    )


def test_round_trip_and_torn_last_line(tmp_path: Path) -> None:
    log = DialogueProgressLog(tmp_path / "run.jsonl")
    log.start(META)
    log.append(_row(0))
    with log.path.open("a", encoding="utf-8") as f:
        f.write('{"id": "d1#2", "templ')  # killed mid-write
    meta, rows = log.read()
    assert meta == META and rows == [_row(0)]
    assert log.meta_path == tmp_path / "run.meta.json"


def test_resume_without_a_log_starts_fresh(tmp_path: Path) -> None:
    log = DialogueProgressLog(tmp_path / "run.jsonl")
    assert log.resume(META) == [] and log.read() == (META, [])
