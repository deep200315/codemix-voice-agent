"""The seam where a reply gets produced once safety rules let the turn through.

`DialogueManager` calls a `Responder`; the default retrieves context and asks one LLM.
Task 13's turn router plugs in as another `Responder` (small / large / clarify / cascade).
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from codemix.components.llm.status import reply_with_status
from codemix.domain.dialogue import SessionState
from codemix.domain.enums import StageName
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.services.dialogue.retrieval_query import (
    DEFAULT_K,
    query_form_attrs,
    retrieval_query,
)
from codemix.services.dialogue.signals import TurnSignals
from codemix.services.dialogue.timing import StageTimer


@dataclass(frozen=True)
class TurnInput:
    """Everything known about the caller turn being answered."""

    state: SessionState  # already includes the caller turn, romanized
    transcript: Transcript  # romanized: what the model and the router read
    signals: TurnSignals
    heard: str | None = None  # the transcript as heard (native script kept), for retrieval

    def retrieval_query(self) -> str:
        """The retrieval query with this caller turn as heard (`retrieval_query(heard=)`)."""
        return retrieval_query(self.state.turns, heard=self.heard)


@runtime_checkable
class Responder(Protocol):
    def respond(self, turn: TurnInput, timer: StageTimer) -> AgentReply: ...


class RagLLMResponder:
    """Retrieve top-k chunks for the caller text, then ask a single LLM."""

    def __init__(self, llm: LLM, retriever: Retriever, *, k: int = DEFAULT_K) -> None:
        self.llm = llm
        self.retriever = retriever
        self.k = k

    def respond(self, turn: TurnInput, timer: StageTimer) -> AgentReply:
        with timer(StageName.RAG) as span:
            query = turn.retrieval_query()
            chunks = self.retriever.search(query, k=self.k)
            for key, value in query_form_attrs(self.retriever, query).items():
                span.set(key, value)
            span.set("n_chunks", len(chunks))
            span.set("chunk_ids", ",".join(c.id for c in chunks))
            span.set(
                "scores", ",".join(f"{c.score:.3f}" if c.score is not None else "-" for c in chunks)
            )
        with timer(StageName.LLM) as span:
            result = reply_with_status(self.llm, turn.state.turns, chunks)
            reply = result.reply
            span.set("schema_valid", result.ok)
            if result.error:
                span.set("schema_error", result.error)
            if result.finish_reason:  # "length": cut off at max_new_tokens
                span.set("finish_reason", result.finish_reason)
            span.set("emotion", str(reply.emotion))
            span.set("action", str(reply.action))
        return reply
