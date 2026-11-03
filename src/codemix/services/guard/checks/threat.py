"""Threat check: police, jail, third-party contact, home visits, intimidation.

`allow` drops terms by label for scenarios where the phrase is the job, e.g. a delivery agent
saying the partner "kal aapke ghar aayenge" (`GuardRules.allow_terms`).
"""

from collections.abc import Collection

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext, first_term_violation
from codemix.text.policy_terms import TermCategory, coercion_terms


class ThreatCheck:
    kind = ViolationKind.THREAT

    def __init__(self, allow: Collection[str] = ()) -> None:
        self._terms = tuple(
            t for t in coercion_terms(TermCategory.THREAT) if t.label not in set(allow)
        )

    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
        return first_term_violation(self.kind, self._terms, reply.text)
