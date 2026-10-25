"""Train the learned turn router from judge-scored small/large reply pairs (plan.md §6.2).

Input is a `RouterLabel` JSONL (see `router_labels.py` for producing one): each eval turn's
features plus the judge's score for the small and for the large model's reply. A turn is
labelled LARGE when the large reply wins by more than `delta`. The model is a standardized,
class-balanced logistic regression (needs scikit-learn: the `[router]` extra).
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from codemix.domain.routing_eval import RouterLabel, RouterTrainSummary
from codemix.services.routing.learned import LearnedRouter, vectorize


def read_labels(path: str | Path) -> list[RouterLabel]:
    path = Path(path)
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(RouterLabel.model_validate_json(line))
        except ValidationError as e:
            raise ValueError(f"{path}:{n}: {e}") from e
    return rows


def write_labels(rows: Iterable[RouterLabel], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    return path


def training_arrays(rows: Sequence[RouterLabel], *, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """(X, y): `vectorize`d features (+ embedding) and 1 = LARGE wins by more than delta."""
    dims = {len(r.embedding) for r in rows}
    if len(dims) > 1:
        raise ValueError(f"rows disagree on embedding size: {sorted(dims)}")
    x = np.asarray([vectorize(r.features, r.embedding) for r in rows], dtype=np.float64)
    y = np.asarray([int(r.prefers_large(delta)) for r in rows], dtype=np.int64)
    return x, y


def train_router(
    rows: Sequence[RouterLabel], *, delta: float = 0.0, c: float = 1.0, threshold: float = 0.5
) -> LearnedRouter:
    """Fit P(LARGE wins) on the labelled turns."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, y = training_arrays(rows, delta=delta)
    if len(set(y.tolist())) < 2:
        label = "LARGE" if y.size and y[0] else "SMALL"
        raise ValueError(f"need both classes to train; all {len(y)} rows are {label}")
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=1000)
    )
    model.fit(x, y)
    return LearnedRouter(model, threshold=threshold, embed_dim=len(rows[0].embedding))


def train_router_file(
    labels: str | Path,
    out: str | Path,
    *,
    delta: float = 0.0,
    c: float = 1.0,
    threshold: float = 0.5,
) -> RouterTrainSummary:
    """Read labels, train, save the router to `out` and summarize the run."""
    rows = read_labels(labels)
    router = train_router(rows, delta=delta, c=c, threshold=threshold)
    path = router.save(out)
    x, y = training_arrays(rows, delta=delta)
    predicted = np.asarray(router.model.predict_proba(x))[:, 1] >= threshold
    return RouterTrainSummary(
        n_rows=len(rows),
        n_large=int(y.sum()),
        delta=delta,
        threshold=threshold,
        embed_dim=router.embed_dim,
        train_accuracy=float((predicted == y.astype(bool)).mean()),
        model_path=str(path),
    )
