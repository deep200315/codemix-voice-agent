"""The gate contract: look at one row, return why it is rejected or None to keep it."""

from collections.abc import Callable

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.synth import Rejection, SynthRow

Gate = Callable[[SynthRow], Rejection | None]


def all_turns(row: SynthRow) -> tuple[Turn, ...]:
    """History plus the reply as a final agent turn."""
    reply = Turn(
        speaker=Speaker.AGENT,
        text=row.reply.text,
        emotion=row.reply.emotion,
        action=row.reply.action,
    )
    return (*row.history, reply)
