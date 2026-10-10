"""Train/test split by template, never by row (plan.md Review Focus #2).

Rows from one template share persona and situation, so a row-level split would leak
near-identical dialogues into the test set and inflate every downstream metric.
"""

import random
from collections.abc import Sequence

from codemix.domain.synth import SynthRow


def split_by_template(
    rows: Sequence[SynthRow], test_frac: float = 0.15, seed: int = 0
) -> tuple[list[SynthRow], list[SynthRow]]:
    """Deterministic (train, test); no template_id appears in both. Row order is preserved."""
    if not 0.0 <= test_frac < 1.0:
        raise ValueError(f"test_frac must be in [0, 1), got {test_frac}")
    ids = sorted({r.template_id for r in rows})  # sorted: independent of input order
    random.Random(seed).shuffle(ids)
    n_test = round(len(ids) * test_frac)
    if test_frac > 0 and len(ids) > 1:
        n_test = min(max(n_test, 1), len(ids) - 1)  # keep both sides non-empty
    test_ids = set(ids[:n_test])
    train = [r for r in rows if r.template_id not in test_ids]
    test = [r for r in rows if r.template_id in test_ids]
    return train, test
