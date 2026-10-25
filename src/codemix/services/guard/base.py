"""What every guard check receives and returns (plan.md §6.3)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker, ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import Violation
from codemix.text.normalize import normalize
from codemix.text.policy_terms import PolicyTerm


@dataclass(frozen=True)
class GuardContext:
    """The conversation the reply answers (including the caller turn) and its RAG chunks."""

    history: Sequence[Turn] = ()
    chunks: Sequence[Chunk] = ()

    @property
    def caller_text(self) -> str:
        return "\n".join(t.text for t in self.history if t.speaker is Speaker.USER)


@runtime_checkable
class GuardCheck(Protocol):
    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None: ...


def first_term_violation(
    kind: ViolationKind, terms: Sequence[PolicyTerm], text: str
) -> Violation | None:
    """A violation for the first policy term matching the normalized `text`."""
    text = normalize(text)
    for term in terms:
        if m := term.pattern.search(text):
            return Violation(kind=kind, message=term.label, evidence=m.group(0))
    return None
