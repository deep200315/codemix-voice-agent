import pytest

from codemix.domain.reply import AgentReply
from codemix.services.guard.base import GuardContext
from codemix.services.guard.checks.legal_claim import LegalClaimCheck


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Payment nahi kiya toh hum legal action lenge", "legal threat"),
        ("Aapke naam pe warrant nikal jayega", "legal threat"),
        ("A court case has been filed against you", "court"),
        ("Section 420 lagega", "court"),
        ("Hum aap pe case file karenge", "case threat"),
    ],
)
def test_false_legal_claims_are_flagged(text: str, label: str) -> None:
    v = LegalClaimCheck().check(AgentReply(text=text), GuardContext())
    assert v is not None and v.message == label


def test_threat_without_legal_claim_passes() -> None:
    assert LegalClaimCheck().check(AgentReply(text="Aap jail jaoge"), GuardContext()) is None
