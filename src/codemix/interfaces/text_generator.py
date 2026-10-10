from typing import Protocol, runtime_checkable


@runtime_checkable
class TextGenerator(Protocol):
    """Raw text completion, e.g. a large teacher LLM used to write synthetic dialogues."""

    def generate(self, prompt: str, *, max_tokens: int, temperature: float) -> str: ...
