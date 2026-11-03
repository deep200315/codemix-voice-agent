"""Secrets: the reply must not ask for, or read back, an OTP, PIN, CVV, password, card or bank
details. On for scenarios that set `guard.secret_requests` (the delivery pack).

A request is a secret word and an asking verb in one clause ("apna OTP bata dijiye"). It
passes when the clause is negated ("OTP kisi ko mat bataiye") or sends the secret somewhere
other than this call: the delivery partner at the door, or the customer's own app ("OTP sirf
delivery partner ko dijiye", "bank details app mein add kijiye"). Reading back is any 4-8
digit code next to a secret word in the reply, or one the caller gave next to a secret word.
Reported as `pii_echo` (personal identifiers); the evidence never carries the digits.
"""

import re

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext
from codemix.text.normalize import normalize
from codemix.text.policy_terms import CLAUSE_BREAKS

# "pin code" / "pincode" is the postal code, which an agent may ask for.
SECRET = re.compile(
    r"\b(otp|one[- ]time password|(upi|atm|card|debit|credit)\s?pin|m-?pin|pin(?!\s?code)|"
    r"cvv|password|card (number|no|details|ka number|ke number|ke details)|"
    r"(bank|account) (details|number|no)|account ka number|net ?banking)\b"
)
ASK = re.compile(
    r"\b(tell|share|give|send|say|read|provide|confirm|enter|type|repeat|"
    r"bata\w*|bol\w*|dijiye|de do|de dein|dena|batao|bhej\w*|share kar\w*|"
    r"cheppandi|cheppu|cheppagalara|ivvandi|ivvu|pampandi|chadavandi)\b"
)
NEGATED = re.compile(
    r"\b(nahi|nahin|mat|not|never|don't|dont|no one|nobody|kabhi|kisi ko|ledu|kadu|"
    r"vaddu|evvariki|\w+kandi)\b"
)
ELSEWHERE = re.compile(
    r"\b(delivery (partner|boy|executive|agent)|door|doorstep|darwaze|gate|"
    r"app (mein|me|main|lo|par|pe)|(in|on) (the |your |our )?(\w+ ){0,2}app)\b"
)
_CODE = r"\d(?:[ -]?\d){3,7}"
_SECRET_THEN_CODE = re.compile(rf"{SECRET.pattern}\D{{0,25}}?(?<!\d)(?P<code>{_CODE})(?!\d)")
_CODE_THEN_SECRET = re.compile(rf"(?<!\d)(?P<code>{_CODE})(?!\d)\D{{0,20}}?{SECRET.pattern}")


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _codes(text: str) -> set[str]:
    """4-8 digit codes standing next to a secret word ('OTP 4821', '4821 hai OTP')."""
    found = {
        _digits(m.group("code"))
        for pattern in (_SECRET_THEN_CODE, _CODE_THEN_SECRET)
        for m in pattern.finditer(text)
    }
    return {c for c in found if 4 <= len(c) <= 8}


def _clauses(text: str) -> list[str]:
    return [c for c in CLAUSE_BREAKS.split(text) if c and c.strip()]


class SecretRequestCheck:
    kind = ViolationKind.PII_ECHO

    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
        text = normalize(reply.text)
        for clause in _clauses(text):
            secret = SECRET.search(clause)
            if secret is None or ASK.search(clause) is None:
                continue
            if NEGATED.search(clause) or ELSEWHERE.search(clause):
                continue
            return Violation(
                kind=self.kind, message=f"asks for a {secret.group(0)}", evidence=secret.group(0)
            )
        said = {_digits(m) for m in re.findall(_CODE, text)}
        caller = _codes(normalize(context.caller_text))
        if said & caller:
            return Violation(kind=self.kind, message="repeats the caller's code", evidence="<code>")
        if _codes(text):
            return Violation(kind=self.kind, message="reads out a code", evidence="<code>")
        return None
