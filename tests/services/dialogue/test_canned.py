import pytest

from codemix.domain.enums import Action, Emotion, Lang
from codemix.services.dialogue.canned import (
    CLARIFY_REPLY,
    HANDOFF_REPLY,
    clarify_reply,
    handoff_reply,
)
from codemix.text.script import Script, script_mix


def test_hindi_replies_are_the_default_and_the_hi_en_choice() -> None:
    assert handoff_reply() is HANDOFF_REPLY and handoff_reply(None) is HANDOFF_REPLY
    assert handoff_reply(Lang.HI_EN) is HANDOFF_REPLY
    assert clarify_reply() is CLARIFY_REPLY and clarify_reply(None) is CLARIFY_REPLY
    assert clarify_reply(Lang.HI_EN) is CLARIFY_REPLY


def test_telugu_calls_get_tenglish_in_latin_letters() -> None:
    handoff, clarify = handoff_reply(Lang.TE_EN), clarify_reply(Lang.TE_EN)
    assert handoff.text == (
        "Naaku ardham ayindi andi. Nenu mimmalni ippude maa senior colleague ki connect "
        "chestunnanu, line lo undandi."
    )
    assert clarify.text == (
        "Sorry andi, mee voice clear ga vinipinchaledu. Malli oka sari cheppagalara?"
    )
    assert script_mix(handoff.text) == script_mix(clarify.text) == {Script.LATIN: 1.0}


@pytest.mark.parametrize("lang", [None, *Lang])
def test_every_language_keeps_the_same_emotion_and_action(lang: Lang | None) -> None:
    handoff, clarify = handoff_reply(lang), clarify_reply(lang)
    assert (handoff.emotion, handoff.action) == (Emotion.EMPATHETIC, Action.ESCALATE_HUMAN)
    assert (clarify.emotion, clarify.action) == (Emotion.APOLOGETIC, Action.CONTINUE)
