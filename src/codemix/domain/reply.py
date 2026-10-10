from codemix.domain.base import DomainModel
from codemix.domain.enums import Action, Emotion


class AgentReply(DomainModel):
    """What the dialogue LLM must return. Its JSON schema drives constrained decoding (Task 5)."""

    text: str
    emotion: Emotion = Emotion.NEUTRAL
    action: Action = Action.CONTINUE
    citations: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, raw: str | bytes) -> "AgentReply":
        return cls.model_validate_json(raw)

    def to_json(self) -> str:
        return self.model_dump_json()
