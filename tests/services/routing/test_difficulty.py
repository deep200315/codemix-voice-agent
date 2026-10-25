from collections.abc import Callable
from typing import Any

import pytest

from codemix.domain.routing import TurnFeatures
from codemix.services.routing.difficulty import hard_turn_reason

MakeFeatures = Callable[..., TurnFeatures]


@pytest.mark.parametrize(
    ("update", "reason"),
    [
        ({"dispute_flag": True}, "dispute"),
        ({"caller_sentiment": -0.6}, "negative_sentiment"),
        ({"asr_confidence": 0.6}, "borderline_asr"),
        ({"retrieval_top_score": 0.1}, "weak_retrieval"),
        ({"utterance_length": 40}, "long_utterance"),
    ],
)
def test_hard_turns(make_features: MakeFeatures, update: dict[str, Any], reason: str) -> None:
    found = hard_turn_reason(make_features(**update), tau=0.5)
    assert found is not None and found.startswith(reason)


def test_easy_turn(make_features: MakeFeatures) -> None:
    assert hard_turn_reason(make_features(), tau=0.5) is None
    assert hard_turn_reason(make_features(retrieval_top_score=None), tau=0.5) is None
