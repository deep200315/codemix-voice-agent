"""Scores one synthetic row the way the live agent answers it (Task 11)."""

import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from codemix.components.llm.reply_parser import ParseResult
from codemix.domain.dialogue import Turn
from codemix.domain.dialogue_eval import DialogueRowResult
from codemix.domain.enums import Speaker
from codemix.domain.retrieval import Chunk
from codemix.domain.synth import SynthRow
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.services.dialogue.retrieval_query import retrieval_query
from codemix.services.dialogue.signals import Intent, detect_signals
from codemix.synth.gates.language_mix import indic_share
from codemix.synth.gates.policy import PolicyGate

Clock = Callable[[], float]


@runtime_checkable
class StatusLLM(Protocol):
    def reply_with_status(
        self, history: Sequence[Turn], context: Sequence[Chunk]
    ) -> ParseResult: ...


class _AssumeValid:
    """Adapts an LLM without schema status (stubs); every reply counts as schema-valid."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def reply_with_status(self, history: Sequence[Turn], context: Sequence[Chunk]) -> ParseResult:
        return ParseResult(reply=self.llm.reply(history, context), ok=True)


def as_status_llm(llm: LLM | StatusLLM) -> StatusLLM:
    if isinstance(llm, StatusLLM):
        return llm
    return _AssumeValid(llm)


def row_id(row: SynthRow) -> str:
    return f"{row.dialogue_id}#{len(row.history)}"


def _caller_turns(history: Sequence[Turn]) -> list[str]:
    return [t.text for t in history if t.speaker is Speaker.USER]


def score_row(
    llm: StatusLLM,
    row: SynthRow,
    retriever: Retriever,
    gate: PolicyGate,
    *,
    k: int,
    cold: bool = False,
    clock: Clock = time.perf_counter,
) -> DialogueRowResult:
    callers = _caller_turns(row.history)
    last = callers[-1] if callers else ""
    t0 = clock()
    context = retriever.search(retrieval_query(row.history), k=k)[:k]
    t1 = clock()
    result = llm.reply_with_status(row.history, context)
    t2 = clock()
    lang = row.persona.lang
    return DialogueRowResult(
        id=row_id(row),
        template_id=row.template_id,
        dialogue_id=row.dialogue_id,
        lang=lang,
        situation=row.situation,
        caller_text=last,
        gold=row.reply,
        pred=result.reply,
        schema_ok=result.ok,
        parse_error=result.error,
        context_ids=tuple(c.id for c in context),
        caller_indic_share=indic_share(" ".join(callers), lang),
        reply_indic_share=indic_share(result.reply.text, lang),
        policy_violation=gate.violation(result.reply.text),
        already_paid=row.situation == "already_paid"
        or detect_signals(last).intent is Intent.ALREADY_PAID,
        retrieval_ms=1000 * (t1 - t0),
        llm_ms=1000 * (t2 - t1),
        cold=cold,
        finished_at=datetime.now(UTC),
    )
