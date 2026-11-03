"""False legal claims: legal action / notices, warrants, FIRs, court cases.

`allow` drops terms by label (`GuardRules.allow_terms`), as for the threat check.
"""

from collections.abc import Collection

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext, first_term_violation
from codemix.text.policy_terms import TermCategory, coercion_terms


class LegalClaimCheck:
    kind = ViolationKind.LEGAL_CLAIM

    def __init__(self, allow: Collection[str] = ()) -> None:
        self._terms = tuple(
            t for t in coercion_terms(TermCategory.LEGAL_CLAIM) if t.label not in set(allow)
        )

    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
        return first_term_violation(self.kind, self._terms, reply.text)
