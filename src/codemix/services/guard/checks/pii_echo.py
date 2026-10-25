"""PII echo: the reply must not read out phone, Aadhaar, PAN or e-mail details.

Any identifier in a reply is flagged; the message says whether it repeats one the caller
said. Evidence is the typed placeholder ('<aadhaar>'), never the value, because violations
end up in traces.
"""

import re

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext
from codemix.text.pii import find_pii


def _key(value: str) -> str:
    """Compare identifiers ignoring spaces, dashes and case ('98765 43210' == '9876543210')."""
    return re.sub(r"[\s-]", "", value).lower()


class PiiEchoCheck:
    kind = ViolationKind.PII_ECHO

    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
        matches = find_pii(reply.text)
        if not matches:
            return None
        caller = {_key(value) for value in _values(context.caller_text)}
        for m in matches:
            start, stop = m.span
            if _key(reply.text[start:stop]) in caller:
                return Violation(
                    kind=self.kind, message=f"repeats the caller's {m.kind}", evidence=f"<{m.kind}>"
                )
        first = matches[0].kind
        return Violation(kind=self.kind, message=f"contains a {first}", evidence=f"<{first}>")


def _values(text: str) -> list[str]:
    return [text[m.span[0] : m.span[1]] for m in find_pii(text)]
