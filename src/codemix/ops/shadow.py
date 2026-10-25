"""Shadow mode: replay logged turns through a candidate agent, score it, never speak (§8.4).

The candidate is text in, reply out (`AgentLike`), so there is no TTS in the loop to call;
`DialogueAgent.from_pipeline` uses only a pipeline's dialogue manager. Replays run under a
"shadow:" session prefix so they never touch a live call's state, and a candidate that raises
is recorded in the report instead of stopping the replay.
"""

from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import Protocol

from codemix.domain.reply import AgentReply
from codemix.domain.rollout import ShadowReport, ShadowTurn
from codemix.domain.traffic import TrafficRecord
from codemix.services.dialogue.manager import DialogueManager
from codemix.services.pipeline.pipeline import Pipeline
from codemix.text.normalize import normalize

ShadowScorer = Callable[[AgentReply, AgentReply], Mapping[str, float]]  # (logged, candidate)

SESSION_PREFIX = "shadow:"


class AgentLike(Protocol):
    def respond(self, session_id: str, caller_text: str) -> AgentReply: ...


class DialogueAgent:
    """`AgentLike` over a dialogue manager (escalation rules, RAG, LLM), no audio stages."""

    def __init__(self, manager: DialogueManager) -> None:
        self.manager = manager

    @classmethod
    def from_pipeline(cls, pipeline: Pipeline) -> "DialogueAgent":
        return cls(pipeline.dialogue)

    def respond(self, session_id: str, caller_text: str) -> AgentReply:
        return self.manager.step(session_id, caller_text)


def reply_match(logged: AgentReply, candidate: AgentReply) -> dict[str, float]:
    """Cheap default scorer: same action, same emotion, word overlap (Jaccard)."""
    a = set(normalize(logged.text, for_scoring=True).split())
    b = set(normalize(candidate.text, for_scoring=True).split())
    return {
        "action_match": float(logged.action is candidate.action),
        "emotion_match": float(logged.emotion is candidate.emotion),
        "text_overlap": len(a & b) / len(a | b) if a | b else 1.0,
    }


def run_shadow(
    records: Iterable[TrafficRecord],
    candidate: AgentLike,
    scorer: ShadowScorer = reply_match,
    *,
    candidate_name: str = "candidate",
) -> ShadowReport:
    """Replay records in log order (so each session's history builds up as it did live)."""
    records = list(records)
    turns: list[ShadowTurn] = []
    skipped = 0
    for r in records:
        if r.transcript is None or not r.transcript.text:
            skipped += 1
            continue
        base = {"session_id": r.session_id, "ts": r.ts, "caller_text": r.transcript.text}
        try:
            reply = candidate.respond(SESSION_PREFIX + r.session_id, r.transcript.text)
        except Exception as e:  # a broken candidate is a finding, not a crash
            turns.append(ShadowTurn(**base, logged=r.reply, error=f"{type(e).__name__}: {e}"))
            continue
        scores = dict(scorer(r.reply, reply))
        turns.append(ShadowTurn(**base, logged=r.reply, candidate=reply, scores=scores))
    return ShadowReport(
        candidate=candidate_name,
        baseline=", ".join(sorted({r.config_name for r in records})),
        created_at=datetime.now(UTC),
        turns=tuple(turns),
        skipped=skipped,
    )


def _cell(reply: AgentReply | None, error: str | None = None) -> str:
    if reply is None:
        return f"**error:** {error}".replace("|", "\\|")
    return f"{reply.text} _({reply.emotion}, {reply.action})_".replace("|", "\\|")


def to_markdown(report: ShadowReport, *, max_rows: int = 50) -> str:
    keys = list(report.mean_scores)
    means = ", ".join(f"{k} {v:.2f}" for k, v in report.mean_scores.items()) or "-"
    lines = [
        f"### Shadow replay: {report.candidate} vs {report.baseline}",
        "",
        f"{len(report.turns)} turns replayed ({report.skipped} skipped, "
        f"{report.errors} candidate errors). Mean scores: {means}.",
        "",
        "| caller | logged (baseline) | candidate | " + " | ".join(keys) + " |",
        "|---|---|---|" + "---|" * len(keys),
    ]
    for t in report.turns[:max_rows]:
        scores = " | ".join(f"{t.scores[k]:.2f}" if k in t.scores else "-" for k in keys)
        caller = t.caller_text.replace("|", "\\|")
        lines.append(f"| {caller} | {_cell(t.logged)} | {_cell(t.candidate, t.error)} | {scores} |")
    if len(report.turns) > max_rows:
        lines += ["", f"... {len(report.turns) - max_rows} more turns in the JSON report."]
    return "\n".join([*lines, ""])
