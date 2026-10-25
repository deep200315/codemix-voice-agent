"""Learned turn router: P(LARGE wins) from scalar `TurnFeatures` (plan.md §6.2).

The model is anything sklearn-like with `predict_proba`, so tests inject a fake and
`training/router_train.py` fits a scaled logistic regression. An optional turn embedding
(e.g. BGE-M3) is appended to the scalar features when the model was trained with one.
Saved routers are pickles: load only files you trained yourself.
"""

import pickle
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
_FORMAT = 1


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
            "model": self.model,
            "threshold": self.threshold,
            "embed_dim": self.embed_dim,
            "feature_names": FEATURE_NAMES,
        }
        path.write_bytes(pickle.dumps(bundle))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LearnedRouter":
        bundle = pickle.loads(Path(path).read_bytes())  # trusted, self-trained files only
        if not isinstance(bundle, dict) or bundle.get("format") != _FORMAT:
            raise ValueError(f"{path}: not a codemix router bundle")
        return cls(
            bundle["model"],
            threshold=float(bundle["threshold"]),
            embed_dim=int(bundle["embed_dim"]),
            feature_names=tuple(bundle["feature_names"]),
        )
