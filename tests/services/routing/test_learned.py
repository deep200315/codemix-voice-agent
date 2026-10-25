import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from codemix.domain.routing import TurnFeatures
from codemix.services.routing.learned import FEATURE_NAMES, LearnedRouter, vectorize

MakeFeatures = Callable[..., TurnFeatures]


def test_vectorize_is_fixed_order_with_missing_flags(make_features: MakeFeatures) -> None:
    v = vectorize(make_features(intent="dispute", retrieval_top_score=None, angry_streak=2))
    assert len(v) == len(FEATURE_NAMES)
    named = dict(zip(FEATURE_NAMES, v, strict=True))
    assert named["retrieval_top_score"] == 0.0 and named["has_retrieval_score"] == 0.0
    assert named["intent=dispute"] == 1.0 and named["intent=other"] == 0.0
    assert named["angry_streak"] == 2.0
    assert len(vectorize(make_features(), [0.1, 0.2])) == len(FEATURE_NAMES) + 2


def test_prob_large_uses_the_injected_model(
    make_features: MakeFeatures, make_model: Callable[[float], Any]
) -> None:
    model = make_model(0.8)
    router = LearnedRouter(model)
    assert router.prob_large(make_features()) == pytest.approx(0.8)
    assert model.seen[0].shape == (1, len(FEATURE_NAMES))
    with pytest.raises(ValueError, match="embedding"):
        router.prob_large(make_features(), [0.1])


def test_save_load_round_trip(tmp_path: Path, make_features: MakeFeatures) -> None:
    linear_model = pytest.importorskip("sklearn.linear_model")
    x = np.array([vectorize(make_features(dispute_flag=d)) for d in (False, True) * 5])
    y = np.array([0, 1] * 5)
    model = linear_model.LogisticRegression().fit(x, y)
    path = LearnedRouter(model, threshold=0.4).save(tmp_path / "router.pkl")

    loaded = LearnedRouter.load(path)
    assert loaded.threshold == 0.4 and loaded.embed_dim == 0
    hard, easy = make_features(dispute_flag=True), make_features()
    assert loaded.prob_large(hard) > 0.5 > loaded.prob_large(easy)


def test_load_rejects_stale_feature_sets(tmp_path: Path) -> None:
    bundle = {"format": 1, "model": None, "threshold": 0.5, "embed_dim": 0}
    path = tmp_path / "old.pkl"
    path.write_bytes(pickle.dumps({**bundle, "feature_names": ("asr_confidence",)}))
    with pytest.raises(ValueError, match="different feature set"):
        LearnedRouter.load(path)
    path.write_bytes(pickle.dumps(["not", "a", "bundle"]))
    with pytest.raises(ValueError, match="not a codemix router"):
        LearnedRouter.load(path)
