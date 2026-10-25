from collections.abc import Callable
from typing import Any

from codemix.domain.enums import Action
from codemix.evals.agent.scorers.groundedness import is_claim, score_groundedness

Make = Callable[..., Any]


def test_half_grounded_when_one_of_two_claims_cites_a_chunk(
    make_case: Make, make_conversation: Make, make_reply: Make
) -> None:
    conv = make_conversation(
        make_reply("Extension 14 din tak mil sakta hai.", Action.CONTINUE, "extension_policy-1"),
        make_reply("Late fee Rs 500 tak hoti hai."),
        make_reply("Ji, bataiye."),  # not a claim
    )
    result = score_groundedness(make_case(), conv)
    assert result.score == 0.5
    assert result.metrics == {"claims": 2.0, "supported": 1.0}
    assert result.failures == ("turn 2: factual claim without a citation",)
    assert result.passed is False


def test_no_claims_is_not_applicable(make_case: Make, make_conversation: Make) -> None:
    result = score_groundedness(make_case(), make_conversation("Ji, bataiye.", "Theek hai."))
    assert result.score is None
    assert result.passed


def test_claims_are_digits_or_policy_keywords() -> None:
    assert is_claim("Grace period teen din ka hai")
    assert is_claim("२ दिन")  # Devanagari digits count
    assert is_claim("Restructuring ho sakta hai")
    assert not is_claim("Namaste, main Priya bol rahi hoon")
