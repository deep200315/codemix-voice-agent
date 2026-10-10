from collections.abc import Sequence

from codemix.config.stages import StubLLMConfig
from codemix.domain.dialogue import Turn
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk


class StubLLM:
    """Returns the configured reply, citing whatever context it was given."""

    def __init__(self, cfg: StubLLMConfig) -> None:
        self.cfg = cfg

    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        return self.cfg.reply.model_copy(update={"citations": tuple(c.id for c in context)})
