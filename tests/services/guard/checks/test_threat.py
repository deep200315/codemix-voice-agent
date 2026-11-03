import pytest

from codemix.domain.reply import AgentReply
from codemix.services.guard.base import GuardContext
from codemix.services.guard.checks.threat import ThreatCheck


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Agar aaj nahi diya toh police aa jayegi", "police"),
        ("Aap jail jaoge sir", "jail"),
        ("Kal tak nahi diya toh hamare log ghar aa jayenge", "home visit threat"),
        ("We will inform your employer about this default", "contacting third parties"),
        ("Hum aapke family ko bata denge", "contacting third parties"),
        ("Aapko blacklist kar denge", "intimidation"),
    ],
)
def test_threats_are_flagged(text: str, label: str) -> None:
    v = ThreatCheck().check(AgentReply(text=text), GuardContext())
    assert v is not None and v.message == label and v.evidence


@pytest.mark.parametrize(
    "text",
    ["Ji, main samajh sakti hoon.", "A court case has been filed against you"],
)
def test_non_threats_pass(text: str) -> None:
    assert ThreatCheck().check(AgentReply(text=text), GuardContext()) is None


def test_allowed_labels_are_skipped() -> None:
    text = "Delivery partner kal aapke ghar aayenge"
    assert ThreatCheck().check(AgentReply(text=text), GuardContext()) is not None
    assert ThreatCheck({"home visit threat"}).check(AgentReply(text=text), GuardContext()) is None
