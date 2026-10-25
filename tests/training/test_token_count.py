from typing import Any

from codemix.domain.llm import Message
from codemix.training.token_count import approx_tokens, chat_template_counter

MESSAGES = [Message(role="system", content="abcdef"), Message(role="user", content="कल")]


def test_approx_tokens_counts_utf8_bytes() -> None:
    # "abcdef" = 6 bytes -> 2; "कल" = 6 bytes -> 2; plus 5 per message.
    assert approx_tokens(MESSAGES) == 2 + 5 + 2 + 5


def test_chat_template_counter_uses_the_full_conversation() -> None:
    seen: dict[str, Any] = {}

    class Tok:
        def apply_chat_template(self, conversation: list[dict[str, str]], **kw: Any) -> list[int]:
            seen["conversation"], seen["kw"] = conversation, kw
            return list(range(11))

    assert chat_template_counter(Tok())(MESSAGES) == 11
    assert seen["conversation"] == [m.as_dict() for m in MESSAGES]
    assert seen["kw"] == {"return_dict": False}
