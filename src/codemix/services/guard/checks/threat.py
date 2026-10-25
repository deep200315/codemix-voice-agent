"""Threat check: police, jail, third-party contact, home visits, intimidation."""

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext, first_term_violation
from codemix.text.policy_terms import TermCategory, coercion_terms

_TERMS = coercion_terms(TermCategory.THREAT)


class ThreatCheck:
    kind = ViolationKind.THREAT

    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
        return first_term_violation(self.kind, _TERMS, reply.text)
