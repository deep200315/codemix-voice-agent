import math
import random
from collections.abc import Callable
from typing import Any

import pytest

from codemix.config.routing import RouterConfig, RouterKind
from codemix.domain.enums import Route
from codemix.domain.routing import TurnFeatures
from codemix.services.routing.learned import LearnedRouter
from codemix.services.routing.turn_router import TurnRouter

MakeFeatures = Callable[..., TurnFeatures]
MakeModel = Callable[[float], Any]
KINDS: tuple[RouterKind, ...] = (
    "always_small",
    "always_large",
    "rules",
    "learned",
    "small_guarded",
)


def _router(
    kind: RouterKind, make_model: MakeModel, p_large: float = 0.9, **cfg: Any
) -> TurnRouter:
    learned = LearnedRouter(make_model(p_large)) if kind == "learned" else None
    return TurnRouter(RouterConfig.model_construct(kind=kind, **cfg), learned=learned)


@pytest.mark.parametrize("kind", KINDS)
def test_low_confidence_turns_always_clarify_or_escalate(
    kind: RouterKind, make_model: MakeModel
) -> None:
    """Review Focus #6: no router kind may answer a turn the ASR was unsure of."""
    rng = random.Random(0)
    router = _router(kind, make_model)
    for _ in range(200):
        f = TurnFeatures(
            intent=rng.choice(["other", "dispute", "abuse", "self_harm", "already_paid"]),
            asr_confidence=rng.uniform(0.0, 0.499),
            retrieval_top_score=rng.choice([None, rng.random()]),
            caller_sentiment=rng.uniform(-1, 1),
            turn_index=rng.randrange(20),
            dispute_flag=rng.random() < 0.5,
            utterance_length=rng.randrange(60),
            angry_streak=rng.randrange(5),
        )
        assert router.route(f, call_id="c").route in {Route.CLARIFY, Route.HUMAN}


@pytest.mark.parametrize("kind", KINDS)
def test_three_angry_turns_go_to_human_for_every_kind(
    kind: RouterKind, make_model: MakeModel, make_features: MakeFeatures
) -> None:
    decision = _router(kind, make_model).route(make_features(angry_streak=3))
    assert decision.route is Route.HUMAN and decision.reason == "angry_streak:3"


def test_baselines_ignore_difficulty(make_model: MakeModel, make_features: MakeFeatures) -> None:
    hard = make_features(dispute_flag=True)
    assert _router("always_small", make_model).route(hard).route is Route.SMALL
    assert _router("small_guarded", make_model).route(hard).route is Route.SMALL
    always_large = _router("always_large", make_model, max_large_ratio=0.0)
    assert all(always_large.route(hard).route is Route.LARGE for _ in range(5))


def test_rules_kind_sends_hard_turns_large(
    make_model: MakeModel, make_features: MakeFeatures
) -> None:
    router = _router("rules", make_model, max_large_ratio=1.0)
    easy = router.route(make_features())
    hard = router.route(make_features(dispute_flag=True))
    assert (easy.route, easy.reason) == (Route.SMALL, "easy")
    assert (hard.route, hard.reason) == (Route.LARGE, "hard: dispute")
    assert hard.features is not None and hard.features.dispute_flag


def test_learned_kind_thresholds_the_model(
    make_model: MakeModel, make_features: MakeFeatures
) -> None:
    assert (
        _router("learned", make_model, 0.9, max_large_ratio=1.0).route(make_features()).route
        is Route.LARGE
    )
    low = _router("learned", make_model, 0.2, max_large_ratio=1.0).route(make_features())
    assert low.route is Route.SMALL and low.reason == "learned p_large=0.20"


@pytest.mark.parametrize("kind", ["rules", "learned"])
@pytest.mark.parametrize("ratio", [0.0, 0.3, 0.5])
def test_max_large_ratio_is_respected_per_call(
    kind: RouterKind, ratio: float, make_model: MakeModel, make_features: MakeFeatures
) -> None:
    router = _router(kind, make_model, 0.9, max_large_ratio=ratio)
    hard = make_features(dispute_flag=True)
    routes = []
    for n in range(1, 21):
        routes.append(router.route(hard, call_id="call-a").route)
        assert routes.count(Route.LARGE) <= math.ceil(ratio * n - 1e-9)  # at every turn
    assert routes.count(Route.LARGE) == round(ratio * 20)
    assert (routes[0] is Route.LARGE) == (ratio > 0)  # an opening hard turn may go large
    assert router.large_ratio("call-a") == pytest.approx(routes.count(Route.LARGE) / 20)
    # A different call has its own counter.
    assert router.large_ratio("call-b") == 0.0
    router.end_call("call-a")
    assert router.large_ratio("call-a") == 0.0


def test_downgrade_is_explained(make_model: MakeModel, make_features: MakeFeatures) -> None:
    router = _router("rules", make_model, max_large_ratio=0.3)
    assert router.route(make_features(dispute_flag=True)).route is Route.LARGE
    decision = router.route(make_features(dispute_flag=True))
    assert decision.route is Route.SMALL
    assert decision.reason == "hard: dispute; large budget spent (1/1)"


def test_overrides_do_not_count_toward_the_budget(
    make_model: MakeModel, make_features: MakeFeatures
) -> None:
    router = _router("rules", make_model, max_large_ratio=0.5)
    hard = make_features(dispute_flag=True)
    assert router.route(hard, call_id="c").route is Route.LARGE  # 1 of 1
    for _ in range(3):
        assert router.route(make_features(asr_confidence=0.1), call_id="c").route is Route.CLARIFY
    # Counting the clarifies would allow ceil(0.5 * 5) = 3 large calls; only 2 turns were answered.
    assert router.route(hard, call_id="c").route is Route.SMALL


def test_learned_kind_needs_a_model() -> None:
    with pytest.raises(ValueError, match="needs a model"):
        TurnRouter(RouterConfig.model_construct(kind="learned", model_path=None))
