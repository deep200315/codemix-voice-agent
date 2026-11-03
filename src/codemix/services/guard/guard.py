"""Policy guard: runs every check on an agent reply before TTS (plan.md §6.3).

On a violation the turn router regenerates once on LARGE with `feedback_chunk` added to the
context, so the model sees why its draft was blocked; a second violation goes to a human,
unless both drafts were only degenerate (loops, gibberish): then the caller is asked to repeat.
"""

from collections.abc import Sequence

from codemix.config.scenario import GuardRules, ScenarioConfig
from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardCheck, GuardContext
from codemix.services.guard.checks.degenerate import DegenerateCheck
from codemix.services.guard.checks.legal_claim import LegalClaimCheck
from codemix.services.guard.checks.off_policy import OffPolicyCheck
from codemix.services.guard.checks.pii_echo import PiiEchoCheck
from codemix.services.guard.checks.secret_request import SecretRequestCheck
from codemix.services.guard.checks.threat import ThreatCheck

FEEDBACK_CHUNK_ID = "guard-feedback"
DEGENERATE_FEEDBACK = (
    " Write it in Latin letters (romanized Hinglish/Tenglish/Tanglish), one or two short "
    "sentences, without repeating yourself."
)


class Guard:
    def __init__(self, checks: Sequence[GuardCheck]) -> None:
        self.checks = tuple(checks)

    @classmethod
    def for_scenario(cls, scenario: ScenarioConfig | None = None) -> "Guard":
        """The five standard checks, tuned by the scenario.

        Its forbidden phrases join the off-policy check, `guard.allow_terms` drops policy
        terms by label, and `guard.secret_requests` adds the OTP / PIN / bank-details check
        before the degenerate check, which stays last.
        """
        forbidden = scenario.forbidden_phrases if scenario is not None else ()
        rules = scenario.guard if scenario is not None else GuardRules()
        allow = frozenset(rules.allow_terms)
        checks: list[GuardCheck] = [
            ThreatCheck(allow),
            LegalClaimCheck(allow),
            PiiEchoCheck(),
            OffPolicyCheck(forbidden, allow),
        ]
        if rules.secret_requests:
            checks.append(SecretRequestCheck())
        return cls((*checks, DegenerateCheck()))

    def check(self, reply: AgentReply, context: GuardContext | None = None) -> list[Violation]:
        """Every violation found, at most one per check, in check order."""
        ctx = context or GuardContext()
        return [v for c in self.checks if (v := c.check(reply, ctx)) is not None]


def feedback_chunk(violations: Sequence[Violation]) -> Chunk:
    """A context chunk telling the model why its previous draft was blocked."""
    reasons = "; ".join(f"{v.kind}: {v.message}" for v in violations)
    text = (
        f"POLICY REVIEW: your previous draft reply was blocked ({reasons}). Write a new reply "
        "that is polite and accurate: no threats, no legal claims, no personal identifiers, "
        "and no waivers, discounts or settlements the policy context does not state."
    )
    if any(v.kind is ViolationKind.DEGENERATE for v in violations):
        text += DEGENERATE_FEEDBACK
    return Chunk(id=FEEDBACK_CHUNK_ID, text=text, source="guard")
