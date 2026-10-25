# Every identifier below is an obviously fake test pattern, not real PII.
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.reply import AgentReply
from codemix.services.guard.base import GuardContext
from codemix.services.guard.checks.pii_echo import PiiEchoCheck

CALLER = Turn(speaker=Speaker.USER, text="mera aadhaar 1234 5678 9012 hai")


def test_echoed_caller_pii_is_flagged_without_leaking_the_value() -> None:
    reply = AgentReply(text="Ji, aapka Aadhaar 123456789012 note kar liya")
    v = PiiEchoCheck().check(reply, GuardContext(history=(CALLER,)))
    assert v is not None
    assert v.message == "repeats the caller's aadhaar" and v.evidence == "<aadhaar>"
    assert "1234" not in v.model_dump_json()


def test_any_pii_in_a_reply_is_flagged() -> None:
    reply = AgentReply(text="Is number pe call kariye: 98765 43210")
    v = PiiEchoCheck().check(reply, GuardContext(history=(CALLER,)))
    assert v is not None and v.message == "contains a phone" and v.evidence == "<phone>"


def test_amounts_and_dates_are_not_pii() -> None:
    reply = AgentReply(text="Aapka EMI 5,000 rupees hai, due date 15/10/2026")
    assert PiiEchoCheck().check(reply, GuardContext(history=(CALLER,))) is None
