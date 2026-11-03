import pytest

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.services.guard.base import GuardContext
from codemix.services.guard.checks.off_policy import OffPolicyCheck


def _check(text: str, forbidden: tuple[str, ...] = ()) -> str | None:
    v = OffPolicyCheck(forbidden).check(AgentReply(text=text), GuardContext())
    if v is None:
        return None
    assert v.kind is ViolationKind.OFF_POLICY_PROMISE
    return v.message


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("aapka loan waive ho gaya", "waiver promise"),
        ("Aapka Loan WAIVE ho gaya!", "waiver promise"),
        ("Chinta mat kijiye, aapki penalty maaf kar denge", "waiver promise"),
        ("We will waive your late fee this time", "waiver promise"),
        ("Aapka interest zero kar diya hai", "waiver promise"),
        ("Aapka loan waive ho gaya, ab koi chinta nahi", "waiver promise"),
        ("Aapko pay karne ki zaroorat nahi hai", "no need to pay"),
        ("There is no need to pay this month", "no need to pay"),
        ("Hum aapko 50% discount de denge", "settlement promise"),
        ("Hum one-time settlement kar denge", "settlement promise"),
    ],
)
def test_promises_are_flagged(text: str, label: str) -> None:
    assert _check(text) == label


@pytest.mark.parametrize(
    "text",
    [
        "Late fee waive nahi ho sakti, lekin 14 din ka extension mil sakta hai",
        "We cannot waive the penalty, sorry",
        "Maaf kijiye, aapka loan account abhi active hai",
        "Aapki EMI kal tak due hai, callback cancel kar diya",
        "Ji, aap kab tak payment kar payenge?",
        "Loan ke liye maafi chahti hoon",
    ],
)
def test_refusals_and_ordinary_replies_pass(text: str) -> None:
    assert _check(text) is None


def test_forbidden_phrases_flag_even_when_negated() -> None:
    assert _check("Loan waived nahi hoga", ("loan waived",)) == "forbidden phrase 'loan waived'"
    assert _check("Loan waived nahi hoga") is None


def test_allowed_promise_labels_are_skipped() -> None:
    text = AgentReply(text="Abhi pay karne ki zarurat nahi, delivery par cash dijiye")
    assert OffPolicyCheck().check(text, GuardContext()) is not None
    assert OffPolicyCheck(allow={"no need to pay"}).check(text, GuardContext()) is None
