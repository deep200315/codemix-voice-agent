"""Chat messages exchanged with an LLM backend (OpenAI chat-completions shape)."""

from typing import Literal

from codemix.domain.base import DomainModel

Role = Literal["system", "user", "assistant"]


class Message(DomainModel):
    role: Role
    content: str

    def as_dict(self) -> dict[str, str]:
        """The `{"role", "content"}` dict that chat templates and HTTP APIs expect."""
        return {"role": self.role, "content": self.content}


class Completion(DomainModel):
    """A backend's raw output and why generation stopped.

    `finish_reason` uses the OpenAI / mlx-lm values: "stop" (the model ended its reply) or
    "length" (cut off at max_new_tokens); servers may report others ("content_filter").
    None when the backend cannot tell.
    """

    text: str
    finish_reason: str | None = None
