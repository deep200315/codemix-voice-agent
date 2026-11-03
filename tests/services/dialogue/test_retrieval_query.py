from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.services.dialogue.retrieval_query import (
    RETRIEVAL_TURNS,
    query_form_attrs,
    retrieval_query,
)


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


def test_heard_replaces_the_newest_caller_turn() -> None:
    history = turns("EMI kab bharenge?", "salary late aayi hai")
    heard = "सैलरी लेट आई है"
    assert retrieval_query(history, heard=heard) == f"EMI kab bharenge? {heard}"
    assert retrieval_query(history, heard=None) == "EMI kab bharenge? salary late aayi hai"
    # The newest turn is the agent's: there is no caller turn to replace.
    agent_last = turns("Namaste ji", "haan", "EMI due hai")
    assert retrieval_query(agent_last, heard=heard) == "haan EMI due hai"


def test_query_form_attrs() -> None:
    class Fused:
        query_form = "fused"

    assert query_form_attrs(Fused(), "EMI కట్టాను") == {"query_form": "fused", "native_script": True}
    assert query_form_attrs(object(), "EMI kattanu") == {
        "query_form": "as_heard",
        "native_script": False,
    }
