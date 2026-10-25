from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.services.dialogue.retrieval_query import RETRIEVAL_TURNS, retrieval_query


def turns(*texts: str) -> list[Turn]:
    speakers = [Speaker.AGENT, Speaker.USER]
    return [Turn(speaker=speakers[i % 2], text=t) for i, t in enumerate(texts)]


def test_uses_the_last_two_turns() -> None:
    history = turns("Namaste ji", "haan bolo", "EMI due hai", "extension mil sakta hai?")
    assert RETRIEVAL_TURNS == 2
    assert retrieval_query(history) == "EMI due hai extension mil sakta hai?"


def test_short_and_empty_histories() -> None:
    assert retrieval_query(turns("Namaste ji")) == "Namaste ji"
    assert retrieval_query([]) == ""
