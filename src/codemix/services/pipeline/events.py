"""Per-turn callbacks, fired as the stages finish, for callers that stream a turn.

The WebSocket server sends each one on as it arrives instead of waiting for the whole reply to
be synthesized: `on_transcript` fires once normalization is done (before LID and the dialogue
stack), `on_reply` once the dialogue stack (LLM + guard) returns (before any synthesis), and
`on_audio` once per synthesized sentence, in order. `PipelineResult` still carries it all at
the end, so the turn log and the evals are unchanged.
"""

from typing import Protocol, runtime_checkable

import numpy as np

from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript


@runtime_checkable
class PipelineEvents(Protocol):
    def on_transcript(self, transcript: Transcript | None) -> None: ...

    def on_reply(self, reply: AgentReply) -> None: ...

    def on_audio(self, chunk: np.ndarray, sample_rate: int) -> None: ...


class NullEvents:
    """The default: nobody is listening."""

    def on_transcript(self, transcript: Transcript | None) -> None:
        pass

    def on_reply(self, reply: AgentReply) -> None:
        pass

    def on_audio(self, chunk: np.ndarray, sample_rate: int) -> None:
        pass
