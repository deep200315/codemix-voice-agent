from typing import Any

import pytest

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.router_pairs import SideReply
from codemix.training.router_pair_row import pair_id, to_pair, turn_features


def _history(*caller: str) -> tuple[Turn, ...]:
    turns: list[Turn] = []
    for text in caller:
        turns += [Turn(speaker=Speaker.AGENT, text="Ji."), Turn(speaker=Speaker.USER, text=text)]
    return tuple(turns)


def test_a_calm_caller_turn_resets_the_angry_streak(make_row: Any) -> None:
    angry, calm = "bakwas band karo", "theek hai, kal pay karunga"
    row = make_row(history=_history(angry, angry, calm, angry))
    f = turn_features(row, [], scenario="collections")
    assert f.angry_streak == 1 and f.turn_index == 3
    assert f.retrieval_top_score is None  # no context


def test_to_pair_refuses_replies_that_saw_different_context(make_row: Any) -> None:
    row = make_row()
    small = SideReply(
        id=pair_id(row),
        side="small",
        reply=AgentReply(text="Ji."),
        schema_ok=True,
        context=(Chunk(id="late_fees#1", text="Late fee is 2%."),),
    )
    large = small.model_copy(update={"side": "large", "context": ()})
    with pytest.raises(ValueError, match="different context"):
        to_pair(row, small, large, scenario="collections")
