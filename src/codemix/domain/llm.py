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
