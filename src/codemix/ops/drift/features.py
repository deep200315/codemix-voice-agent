"""Per-turn drift features and the reference window they are compared against (plan.md §8.5).

Scalars: asr_confidence, indic_share (via the quality gate's `indic_share`), utterance_length
(words) and latency_ms (warm turns only). Categoricals: lang, route and intent. Turn texts feed
an injectable embedding fn for MMD. Missing values are dropped per feature, never imputed.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np

from codemix.domain.drift import FeatureReference, ReferenceWindow
from codemix.domain.enums import Lang
from codemix.ops.drift.psi import (
    DEFAULT_BINS,
    bin_proportions,
    category_proportions,
    quantile_edges,
)
from codemix.ops.drift.sources import TurnSample, TurnSource, to_sample
from codemix.services.dialogue.signals import detect_signals
from codemix.synth.gates.language_mix import indic_share

EmbedFn = Callable[[Sequence[str]], np.ndarray]

SCALARS = ("asr_confidence", "indic_share", "utterance_length", "latency_ms")
CATEGORICALS = ("lang", "route", "intent")
DEFAULT_MAX_EMBEDDINGS = 256


@dataclass(frozen=True)
class FeatureWindow:
    n_turns: int
    scalars: dict[str, np.ndarray] = field(default_factory=dict)
    categoricals: dict[str, list[str]] = field(default_factory=dict)
    embeddings: np.ndarray | None = None


def _indic_share(text: str, lang: Lang | None) -> float | None:
    if lang is not None:
        return indic_share(text, lang)
    shares = [s for pair in Lang if (s := indic_share(text, pair)) is not None]
    return max(shares) if shares else None  # unknown pair: the one the words fit best


def turn_scalars(s: TurnSample) -> dict[str, float | None]:
    return {
        "asr_confidence": s.asr_confidence,
        "indic_share": _indic_share(s.text, s.lang) if s.text else None,
        "utterance_length": float(len(s.text.split())) if s.text else None,
        "latency_ms": s.latency_ms,
    }


def turn_categories(s: TurnSample) -> dict[str, str | None]:
    return {
        "lang": s.lang.value if s.lang else None,
        "route": s.route.value if s.route else None,
        "intent": detect_signals(s.text).intent.value if s.text else None,
    }


def extract_features(
    sources: Iterable[TurnSource],
    *,
    embed: EmbedFn | None = None,
    max_embeddings: int = DEFAULT_MAX_EMBEDDINGS,
    seed: int = 0,
) -> FeatureWindow:
    """Scalars and categoricals for every turn; embeddings for a seeded sample of the texts."""
    samples = [to_sample(s) for s in sources]
    scalar_rows = [turn_scalars(s) for s in samples]
    cat_rows = [turn_categories(s) for s in samples]
    texts = [s.text for s in samples if s.text]
    if len(texts) > max_embeddings:
        keep = np.sort(np.random.default_rng(seed).choice(len(texts), max_embeddings, False))
        texts = [texts[i] for i in keep]
    return FeatureWindow(
        n_turns=len(samples),
        scalars={
            k: np.array([v for r in scalar_rows if (v := r[k]) is not None], dtype=float)
            for k in SCALARS
        },
        categoricals={k: [c for r in cat_rows if (c := r[k]) is not None] for k in CATEGORICALS},
        embeddings=np.asarray(embed(texts), dtype=float) if embed is not None and texts else None,
    )


def sample_rows(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """At most `k` rows, drawn without replacement (seeded)."""
    if len(x) <= k:
        return x
    idx = np.sort(np.random.default_rng(seed).choice(len(x), size=k, replace=False))
    return x[idx]


def build_reference(
    sources: Iterable[TurnSource] | FeatureWindow,
    *,
    embed: EmbedFn | None = None,
    embedder: str | None = None,
    bins: int = DEFAULT_BINS,
    max_embeddings: int = DEFAULT_MAX_EMBEDDINGS,
    seed: int = 0,
    source: str = "",
) -> ReferenceWindow:
    """Bin edges + proportions per feature, plus an embedding sample for MMD."""
    w = (
        sources
        if isinstance(sources, FeatureWindow)
        else extract_features(sources, embed=embed, max_embeddings=max_embeddings, seed=seed)
    )
    features: dict[str, FeatureReference] = {}
    for name, values in w.scalars.items():
        if values.size:
            edges = quantile_edges(values, bins)
            props = bin_proportions(values, edges)
            features[name] = FeatureReference(
                name=name,
                kind="scalar",
                edges=tuple(edges.tolist()),
                proportions=tuple(props.tolist()),
                n=int(values.size),
            )
    for name, cats in w.categoricals.items():
        if cats:
            seen = tuple(sorted(set(cats)))
            features[name] = FeatureReference(
                name=name,
                kind="categorical",
                categories=seen,
                proportions=tuple(category_proportions(cats, seen).tolist()),
                n=len(cats),
            )
    emb = () if w.embeddings is None else sample_rows(w.embeddings, max_embeddings, seed)
    return ReferenceWindow(
        created_at=datetime.now(UTC),
        source=source,
        n_turns=w.n_turns,
        features=features,
        embedder=embedder if w.embeddings is not None else None,
        embeddings=tuple(tuple(row) for row in np.asarray(emb, dtype=float).tolist()),
    )
