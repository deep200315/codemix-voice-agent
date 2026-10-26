from collections.abc import Callable
from typing import Any

from codemix.domain.enums import Lang
from codemix.evals.agent.scorers.language import score_language
from codemix.synth.gates.language_mix import detect_lang

Make = Callable[..., Any]

HINGLISH = "sir meri salary late aayi hai, thoda time chahiye"
TENGLISH = "salary inka raaledu andi, next week kadatanu"


def test_matching_mix_scores_one(make_case: Make, make_conversation: Make) -> None:
    conv = make_conversation("Ji, koi baat nahi, aap kab tak pay kar payenge?", callers=[HINGLISH])
    result = score_language(make_case(), conv)
    assert result.score == 1.0 and result.passed


def test_english_reply_to_hinglish_caller_mismatches(
    make_case: Make, make_conversation: Make
) -> None:
    conv = make_conversation("Please tell me the date you will pay.", callers=[HINGLISH])
    result = score_language(make_case(), conv)
    assert result.score == 0.0 and not result.passed
    assert result.failures[0].startswith("turn 1: reply Indic share 0.00 vs caller")


def test_switch_to_tenglish_needs_tenglish_replies(
    make_case: Make, make_conversation: Make
) -> None:
    case = make_case(persona={"switch_to": "tenglish", "switch_at": 2})
    conv = make_conversation(
        "Ji, koi baat nahi, aap kab tak pay kar payenge?",
        "Ji, aap kab tak pay kar payenge?",  # still Hinglish after the switch
        callers=[HINGLISH, TENGLISH],
    )
    result = score_language(case, conv)
    assert result.score == 0.5
    assert "(te-en)" in result.failures[0]


def test_silent_turns_are_skipped(make_case: Make, make_conversation: Make) -> None:
    conv = make_conversation("Hello? Kya aap sun pa rahe hain?", callers=["[silence]"])
    result = score_language(make_case(), conv)
    assert result.score is None and result.passed


def test_detect_lang_prefers_the_default_on_ties() -> None:
    assert detect_lang(TENGLISH, Lang.HI_EN) is Lang.TE_EN
    assert detect_lang("ok thank you", Lang.TE_EN) is Lang.TE_EN
