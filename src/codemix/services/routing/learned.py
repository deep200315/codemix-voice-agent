"""Learned turn router: P(LARGE wins) from scalar `TurnFeatures` (plan.md §6.2).

The model is anything sklearn-like with `predict_proba`, so tests inject a fake and
`training/router_train.py` fits a scaled logistic regression. An optional turn embedding
(e.g. BGE-M3) is appended to the scalar features when the model was trained with one.
Saved routers are plain JSON (scaler + logistic-regression weights), never pickles, so
loading a router file can't run code.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from codemix.domain.routing import TurnFeatures
from codemix.services.dialogue.lexicon import Intent

SCALAR_FEATURES: tuple[str, ...] = (
    "asr_confidence",
    "retrieval_top_score",
    "has_retrieval_score",
    "caller_sentiment",
    "turn_index",
    "dispute_flag",
    "utterance_length",
    "small_model_logprob",
    "has_small_model_logprob",
    "angry_streak",
)
FEATURE_NAMES: tuple[str, ...] = (*SCALAR_FEATURES, *(f"intent={i.value}" for i in Intent))
_FORMAT = 2  # 1 was a pickle; refused on load


class ProbaModel(Protocol):
    def predict_proba(self, x: Any) -> Any: ...


def vectorize(features: TurnFeatures, embedding: Sequence[float] = ()) -> list[float]:
    """Fixed-order numeric vector (`FEATURE_NAMES`, then the embedding). Missing -> 0 + flag."""
    f = features
    scalars = [
        f.asr_confidence,
        f.retrieval_top_score or 0.0,
        float(f.retrieval_top_score is not None),
        f.caller_sentiment,
        float(f.turn_index),
        float(f.dispute_flag),
        float(f.utterance_length),
        f.small_model_logprob or 0.0,
        float(f.small_model_logprob is not None),
        float(f.angry_streak),
    ]
    one_hot = [float(f.intent == i.value) for i in Intent]
    return [*scalars, *one_hot, *(float(v) for v in embedding)]


class LinearProbaModel:
    """A standardized logistic regression, rebuilt from JSON numbers (no sklearn needed)."""

    def __init__(
        self,
        mean: Sequence[float],
        scale: Sequence[float],
        coef: Sequence[float],
        intercept: float,
        classes: Sequence[int] = (0, 1),
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.classes_ = list(classes)

    def predict_proba(self, x: Any) -> Any:
        z = ((np.asarray(x, dtype=np.float64) - self.mean) / self.scale) @ self.coef
        p1 = 1.0 / (1.0 + np.exp(-(z + self.intercept)))
        return np.stack([1.0 - p1, p1], axis=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "classes": self.classes_,
        }


def as_linear(model: Any) -> LinearProbaModel:
    """A fitted make_pipeline(StandardScaler(), LogisticRegression()) as plain numbers."""
    if isinstance(model, LinearProbaModel):
        return model
    steps = [step for _, step in getattr(model, "steps", [])]
    if (
        len(steps) != 2
        or not all(hasattr(steps[0], a) for a in ("mean_", "scale_"))
        or not all(hasattr(steps[1], a) for a in ("coef_", "intercept_", "classes_"))
    ):
        raise TypeError("only a fitted StandardScaler + LogisticRegression pipeline can be saved")
    scaler, lr = steps
    if np.asarray(lr.coef_).shape[0] != 1:
        raise TypeError("only a binary LogisticRegression can be saved")
    return LinearProbaModel(
        scaler.mean_,
        scaler.scale_,
        np.asarray(lr.coef_)[0],
        float(np.asarray(lr.intercept_)[0]),
        [int(c) for c in lr.classes_],
    )


class LearnedRouter:
    """Wraps a fitted probability model; LARGE when P(large wins) >= `threshold`."""

    def __init__(
        self,
        model: ProbaModel,
        *,
        threshold: float = 0.5,
        embed_dim: int = 0,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
    ) -> None:
        if tuple(feature_names) != FEATURE_NAMES:
            raise ValueError("router model was trained on a different feature set; retrain it")
        self.model = model
        self.threshold = threshold
        self.embed_dim = embed_dim

    def prob_large(self, features: TurnFeatures, embedding: Sequence[float] = ()) -> float:
        if len(embedding) != self.embed_dim:
            raise ValueError(f"expected a {self.embed_dim}-dim embedding, got {len(embedding)}")
        x = np.asarray([vectorize(features, embedding)], dtype=np.float64)
        proba = np.asarray(self.model.predict_proba(x))
        classes = list(getattr(self.model, "classes_", [0, 1]))
        return float(proba[0][classes.index(1)])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "format": _FORMAT,
            "model": as_linear(self.model).to_dict(),
            "threshold": self.threshold,
            "embed_dim": self.embed_dim,
            "feature_names": list(FEATURE_NAMES),
        }
        path.write_text(json.dumps(bundle, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LearnedRouter":
        try:
            bundle = json.loads(Path(path).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"{path}: not a codemix router bundle (JSON, format {_FORMAT})") from e
        if not isinstance(bundle, dict) or bundle.get("format") != _FORMAT:
            raise ValueError(f"{path}: not a codemix router bundle (JSON, format {_FORMAT})")
        m = bundle["model"]
        return cls(
            LinearProbaModel(m["mean"], m["scale"], m["coef"], m["intercept"], m["classes"]),
            threshold=float(bundle["threshold"]),
            embed_dim=int(bundle["embed_dim"]),
            feature_names=tuple(bundle["feature_names"]),
        )
