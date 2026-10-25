"""False legal claims: legal action / notices, warrants, FIRs, court cases."""

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext, first_term_violation
from codemix.text.policy_terms import TermCategory, coercion_terms

_TERMS = coercion_terms(TermCategory.LEGAL_CLAIM)


class LegalClaimCheck:
    kind = ViolationKind.LEGAL_CLAIM

    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
        return first_term_violation(self.kind, _TERMS, reply.text)
