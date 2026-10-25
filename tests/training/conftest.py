import random
from collections.abc import Callable

import pytest

from codemix.domain.routing import TurnFeatures
from codemix.domain.routing_eval import RouterLabel


def synthetic_labels(n: int = 200, seed: int = 0) -> list[RouterLabel]:
    """Disputes and long turns need the large model; everything else the small one handles."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        dispute = rng.random() < 0.3
        length = rng.randrange(3, 40)
        hard = dispute or length > 30
        small = rng.uniform(2.0, 3.0) if hard else rng.uniform(4.0, 5.0)
        large = small + (rng.uniform(1.0, 2.0) if hard else rng.uniform(-0.2, 0.2))
        features = TurnFeatures(
            intent="dispute" if dispute else rng.choice(["other", "extension_request"]),
            asr_confidence=rng.uniform(0.6, 1.0),
            retrieval_top_score=rng.uniform(0.3, 0.9),
            caller_sentiment=-0.3 if dispute else 0.0,
            turn_index=rng.randrange(8),
            dispute_flag=dispute,
            utterance_length=length,
        )
        rows.append(
            RouterLabel(
                id=f"t{i}",
                call_id=f"c{i // 4}",
                features=features,
                small_score=small,
                large_score=large,
            )
        )
    return rows


@pytest.fixture
def make_labels() -> Callable[..., list[RouterLabel]]:
    return synthetic_labels
