"""Plain prompt-in, text-out adapter over `OpenAIClient` (used for synthetic data, Task 4)."""

from codemix.components.llm.openai_client import OpenAIClient
from codemix.domain.llm import Message


class OpenAITextGenerator:
    """Satisfies the `TextGenerator` protocol: `generate(prompt, *, max_tokens, temperature)`."""

    def __init__(
        self, client: OpenAIClient, model: str, *, system_prompt: str | None = None
    ) -> None:
        self.client = client
        self.model = model
        self.system_prompt = system_prompt

    def generate(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.7) -> str:
        messages = [Message(role="user", content=prompt)]
        if self.system_prompt:
            messages.insert(0, Message(role="system", content=self.system_prompt))
        return self.client.chat(
            messages, model=self.model, max_tokens=max_tokens, temperature=temperature
        )
