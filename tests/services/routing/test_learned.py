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
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.array([vectorize(make_features(dispute_flag=d)) for d in (False, True) * 5])
    y = np.array([0, 1] * 5)
    model = make_pipeline(StandardScaler(), linear_model.LogisticRegression()).fit(x, y)
    path = LearnedRouter(model, threshold=0.4).save(tmp_path / "router.json")

    loaded = LearnedRouter.load(path)
    assert loaded.threshold == 0.4 and loaded.embed_dim == 0
    hard, easy = make_features(dispute_flag=True), make_features()
    assert loaded.prob_large(hard) > 0.5 > loaded.prob_large(easy)


def test_load_rejects_stale_feature_sets(tmp_path: Path) -> None:
    import json

    model = {"mean": [0.0], "scale": [1.0], "coef": [1.0], "intercept": 0.0, "classes": [0, 1]}
    bundle = {"format": 2, "model": model, "threshold": 0.5, "embed_dim": 0}
    path = tmp_path / "old.json"
    path.write_text(json.dumps({**bundle, "feature_names": ["asr_confidence"]}))
    with pytest.raises(ValueError, match="different feature set"):
        LearnedRouter.load(path)
    path.write_text(json.dumps(["not", "a", "bundle"]))
    with pytest.raises(ValueError, match="not a codemix router"):
        LearnedRouter.load(path)


def test_saved_router_is_json_not_pickle_and_predicts_identically(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from codemix.domain.routing import TurnFeatures
    from codemix.services.routing.learned import FEATURE_NAMES, LearnedRouter, vectorize

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, len(FEATURE_NAMES)))
    y = (x[:, 0] + 0.5 * x[:, 3] > 0).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
    path = LearnedRouter(model, threshold=0.4).save(tmp_path / "router.json")

    data = json.loads(path.read_text(encoding="utf-8"))  # plain JSON: no code runs on load
    assert data["format"] == 2 and data["threshold"] == 0.4
    loaded = LearnedRouter.load(path)
    for i in range(20):
        f = TurnFeatures(
            intent="dispute" if i % 2 else "other",
            asr_confidence=float(i % 5) / 5,
            turn_index=i,
            utterance_length=3 * i,
            caller_sentiment=-0.1 * (i % 3),
        )
        expect = model.predict_proba(np.asarray([vectorize(f)]))[0][1]
        assert abs(loaded.prob_large(f) - expect) < 1e-12


def test_pickled_or_foreign_files_are_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]

    import pytest

    from codemix.services.routing.learned import LearnedRouter

    bad = tmp_path / "router.pkl"
    bad.write_bytes(pickle.dumps({"format": 1}))
    with pytest.raises(ValueError, match="not a codemix router"):
        LearnedRouter.load(bad)


def test_only_linear_models_can_be_saved(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pytest

    from codemix.services.routing.learned import LearnedRouter

    class Fake:
        def predict_proba(self, x):  # type: ignore[no-untyped-def]
            return [[0.5, 0.5]]

    with pytest.raises(TypeError, match="StandardScaler"):
        LearnedRouter(Fake()).save(tmp_path / "r.json")
