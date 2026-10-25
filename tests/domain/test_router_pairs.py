import pytest
from pydantic import ValidationError

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.router_pairs import JudgeScore, RouterPair
from codemix.domain.routing import TurnFeatures


def _pair(**kw: object) -> RouterPair:
    fields: dict[str, object] = {
        "id": "d0#2",
        "call_id": "d0",
        "lang": Lang.TE_EN,
        "situation": "job_loss",
        "features": TurnFeatures(
            intent="other", asr_confidence=1.0, turn_index=0, utterance_length=4
        ),
        "history": (Turn(speaker=Speaker.USER, text="Naaku job poyindi andi"),),
        "context_ids": ("hardship_support#0",),
        "context_texts": ("Hardship plans need income proof.",),
        "small": AgentReply(text="Sare andi."),
        "large": AgentReply(text="Ardham ayyindi andi, hardship plan undi."),
        "small_schema_ok": True,
        "large_schema_ok": True,
        "small_ms": 120.0,
        "large_ms": 340.0,
    }
    return RouterPair.model_validate(fields | kw)


def test_router_pair_round_trips_through_json() -> None:
    pair = _pair()
    assert RouterPair.model_validate_json(pair.model_dump_json()) == pair


def test_context_ids_and_texts_must_line_up() -> None:
    with pytest.raises(ValidationError, match="same length"):
        _pair(context_texts=())


@pytest.mark.parametrize("score", [0.5, 5.5])
def test_judge_scores_stay_on_the_1_to_5_scale(score: float) -> None:
    assert JudgeScore(job_id="j", score_a=1, score_b=5).notes is None
    with pytest.raises(ValidationError):
        JudgeScore(job_id="j", score_a=score, score_b=3)
