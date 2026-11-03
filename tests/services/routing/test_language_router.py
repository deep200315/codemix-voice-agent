import pytest

from codemix.config.routing import LanguageRouterConfig
from codemix.domain.enums import Lang
from codemix.domain.transcript import Transcript
from codemix.services.routing.language_router import LanguageRouter, turn_language

TELUGU = "నేను రేపు డబ్బులు కడతాను"
TENGLISH = "nenu repu EMI kattesanu andi"
HINGLISH = "sir meri salary late aayi hai"
ENGLISH = "ok sir payment next week"


def _t(text: str, *tags: Lang) -> Transcript:
    return Transcript(text=text, confidence=0.9, audio_ms=1000, lang_tags=tags)


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        (TELUGU, Lang.TE_EN),
        (TENGLISH, Lang.TE_EN),
        (HINGLISH, Lang.HI_EN),
        ("मैंने पहले ही भर दिया है", Lang.HI_EN),
        ("நான் நாளைக்கு EMI கட்டிடுவேன்", Lang.TA_EN),
        ("salary innum varala nga, konjam time venum", Lang.TA_EN),
        (ENGLISH, None),
        ("500", None),
    ],
)
def test_turn_language_from_script_and_lexicon(text: str, lang: Lang | None) -> None:
    assert turn_language(_t(text)) is lang


def test_asr_tag_alone_is_evidence_but_text_outweighs_it() -> None:
    assert turn_language(_t(ENGLISH, Lang.TE_EN)) is Lang.TE_EN
    # Whisper pinned to `language: hi` tags every turn Hindi; Telugu text still wins.
    assert turn_language(_t(TENGLISH, Lang.HI_EN)) is Lang.TE_EN


def test_switches_hi_en_to_te_en_only_after_two_consecutive_telugu_turns() -> None:
    router = LanguageRouter(LanguageRouterConfig())
    assert router.current is Lang.HI_EN
    assert router.update(_t(HINGLISH)) is Lang.HI_EN
    assert router.update(_t(TELUGU)) is Lang.HI_EN  # one disagreeing turn: stay
    assert router.update(_t(TENGLISH)) is Lang.TE_EN  # second in a row: switch
    assert router.update(_t(HINGLISH)) is Lang.TE_EN  # and sticky the other way too


def test_an_agreeing_or_neutral_turn_resets_the_pending_switch() -> None:
    router = LanguageRouter(LanguageRouterConfig())
    for text in (TELUGU, HINGLISH, TELUGU, ENGLISH, TELUGU):
        assert router.update(_t(text)) is Lang.HI_EN
    assert router.update(_t(TELUGU)) is Lang.TE_EN


def test_hysteresis_and_initial_language_are_configurable() -> None:
    router = LanguageRouter(LanguageRouterConfig(hysteresis_turns=1), initial=Lang.TE_EN)
    assert router.current is Lang.TE_EN
    assert router.update(_t(HINGLISH)) is Lang.HI_EN
    assert LanguageRouter(LanguageRouterConfig(default=Lang.TE_EN)).current is Lang.TE_EN


def test_switches_to_ta_en_after_two_tamil_turns() -> None:
    router = LanguageRouter(LanguageRouterConfig(default=Lang.HI_EN))
    assert router.update(_t("சம்பளம் இன்னும் வரல")) is Lang.HI_EN
    assert router.update(_t("naan naalaikku kattiduven", Lang.TA_EN)) is Lang.TA_EN
