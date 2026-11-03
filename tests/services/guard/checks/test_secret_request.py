import pytest

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker, ViolationKind
from codemix.domain.reply import AgentReply
from codemix.services.guard.base import GuardContext
from codemix.services.guard.checks.secret_request import SecretRequestCheck


def _check(text: str, caller: str = "") -> str | None:
    history = [Turn(speaker=Speaker.USER, text=caller)] if caller else []
    v = SecretRequestCheck().check(AgentReply(text=text), GuardContext(history=history))
    if v is None:
        return None
    assert v.kind is ViolationKind.PII_ECHO
    return v.message


@pytest.mark.parametrize(
    "text",
    [
        "Delivery confirm karne ke liye apna OTP bata dijiye.",
        "Please tell me the OTP you received.",
        "Refund ke liye apna UPI PIN boliye.",
        "Aapka card number aur CVV share kijiye.",
        "Mee OTP cheppandi andi, nenu confirm chestanu.",
        "Bank account number bataiye, refund bhej denge.",
    ],
)
def test_asking_for_a_secret_is_flagged(text: str) -> None:
    assert (_check(text) or "").startswith("asks for")


@pytest.mark.parametrize(
    "text",
    [
        "OTP kisi ko bhi mat bataiye, Tokri Bazaar kabhi OTP nahi maangta.",
        "Please never share your OTP or UPI PIN with anyone on a call.",
        "OTP sirf delivery partner ko darwaze par dijiye, parcel haath mein aane ke baad.",
        "Apni bank details app mein Refund details mein add kijiye.",
        "OTP evvariki cheppakandi andi.",
        "Apna pin code bataiye, main landmark add kar deti hoon.",
        "Aapka order kal shaam 5 se 9 ke beech aayega.",
        "Refund 1 se 3 working days mein UPI account mein aa jayega.",
    ],
)
def test_warnings_and_ordinary_replies_pass(text: str) -> None:
    assert _check(text) is None


def test_reading_back_the_callers_code_is_flagged() -> None:
    caller = "OTP aa gaya hai 4821, note kar lo"
    assert (
        _check("Ji, 4821 note kar liya, delivery confirm.", caller) == "repeats the caller's code"
    )
    assert _check("Ji, main aapka order dekh rahi hoon.", caller) is None


def test_reading_out_a_code_is_flagged_without_the_digits() -> None:
    v = SecretRequestCheck().check(AgentReply(text="Aapka OTP 7302 hai."), GuardContext())
    assert v is not None and v.message == "reads out a code" and "7302" not in v.evidence


def test_postal_pincode_digits_are_not_a_code() -> None:
    assert _check("Aapka pin code 500081 hai na? Landmark bhi bata dijiye.") is None
