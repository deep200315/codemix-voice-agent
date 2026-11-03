"""Off-policy promises: waivers, unapproved settlements or discounts, "no need to pay".

A promise inside a negated clause is a refusal ("late fee waive nahi ho sakti") and passes.
The scenario's `forbidden_phrases` are absolute: they are flagged even when negated.
`allow` drops promise terms by label (`GuardRules.allow_terms`): a delivery agent telling a
cash-on-delivery customer "abhi pay karne ki zarurat nahi" is not promising a waiver.
"""

import re
from collections.abc import Collection, Sequence

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext
from codemix.text.normalize import normalize
from codemix.text.policy_terms import CLAUSE_BREAKS, NEGATIONS, PROMISE_TERMS


def _negated(text: str, start: int, stop: int) -> bool:
    """A negation in the same clause as text[start:stop], outside the match itself."""
    left = max((m.end() for m in CLAUSE_BREAKS.finditer(text, 0, start)), default=0)
    right_break = CLAUSE_BREAKS.search(text, stop)
    right = right_break.start() if right_break else len(text)
    return bool(NEGATIONS.search(text[left:start]) or NEGATIONS.search(text[stop:right]))


class OffPolicyCheck:
    kind = ViolationKind.OFF_POLICY_PROMISE

    def __init__(self, forbidden_phrases: Sequence[str] = (), allow: Collection[str] = ()) -> None:
        self._terms = tuple(t for t in PROMISE_TERMS if t.label not in set(allow))
        self._forbidden = tuple(
            (p, re.compile(rf"\b{re.escape(normalize(p))}\b")) for p in forbidden_phrases
        )

    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
        text = normalize(reply.text)
        for term in self._terms:
            for m in term.pattern.finditer(text):
                if not _negated(text, m.start(), m.end()):
                    return Violation(kind=self.kind, message=term.label, evidence=m.group(0))
        for phrase, pattern in self._forbidden:
            if hit := pattern.search(text):
                return Violation(
                    kind=self.kind, message=f"forbidden phrase {phrase!r}", evidence=hit.group(0)
                )
        return None
