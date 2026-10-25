"""Token counts for SFT examples, used to size mlx-lm's `max_seq_length`.

mlx-lm truncates sequences longer than `max_seq_length` from the end, which with prompt
masking cuts off the reply being trained on. Count with the real chat template when the
tokenizer is available; the byte-based estimate is a deliberately generous fallback.
"""

import math
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from codemix.domain.llm import Message

TokenCounter = Callable[[Sequence[Message]], int]
APPROX_COUNTER = "approx:utf8_bytes/3+5_per_message"


def approx_tokens(messages: Sequence[Message]) -> int:
    """~3 UTF-8 bytes per token plus chat-template markers; overestimates Qwen on Hinglish."""
    return sum(math.ceil(len(m.content.encode("utf-8")) / 3) + 5 for m in messages)


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: list[dict[str, str]], **kwargs: Any) -> Any: ...


def chat_template_counter(tokenizer: ChatTokenizer) -> TokenCounter:
    """Exact length as mlx-lm's ChatDataset tokenizes it (full conversation, template applied)."""

    def count(messages: Sequence[Message]) -> int:
        ids = tokenizer.apply_chat_template([m.as_dict() for m in messages], return_dict=False)
        return len(ids)

    return count


def load_tokenizer_counter(name: str) -> TokenCounter:
    """Counter backed by a Hugging Face tokenizer (needs `transformers`; uses the HF cache)."""
    from transformers import AutoTokenizer

    return chat_template_counter(AutoTokenizer.from_pretrained(name))
