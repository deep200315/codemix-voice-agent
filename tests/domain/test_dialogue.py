from codemix.domain.dialogue import SessionState, Turn
from codemix.domain.enums import Lang, Speaker


def test_with_turn_returns_new_state() -> None:
    state = SessionState(session_id="s1", scenario="collections", lang=Lang.HI_EN)
    nxt = state.with_turn(Turn(speaker=Speaker.USER, text="salary late aayi hai"))
    assert state.turns == ()
    assert len(nxt.turns) == 1
    assert nxt.turn_index == 1
