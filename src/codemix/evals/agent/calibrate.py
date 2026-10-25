"""Judge calibration against hand labels (plan.md §7.4): Cohen's κ with a publish gate."""

from collections import Counter
from collections.abc import Hashable, Sequence
from pathlib import Path

from codemix.config.settings import get_settings
from codemix.domain.agent_eval import CalibrationItem, CalibrationReport
from codemix.evals.agent.labelling import read_labels
from codemix.evals.agent.rubrics import PASS_SCORE
from codemix.interfaces.judge import Judge


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Chance-corrected agreement of two raters over the same items.

    κ = (p_o - p_e) / (1 - p_e), with p_e from each rater's own label frequencies. When both
    raters always give the same single label (p_e = 1), κ is 1.0.
    """
    if len(a) != len(b):
        raise ValueError(f"rater lengths differ: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("cohens_kappa needs at least one item")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[k] * count_b[k] for k in count_a) / (n * n)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def calibrate(
    judge: Judge,
    labelled_path: str | Path,
    *,
    min_kappa: float | None = None,
    pass_score: float = PASS_SCORE,
) -> CalibrationReport:
    """Score every hand-labelled conversation with the judge; κ on pass/fail at `pass_score`.

    `min_kappa` defaults to `AppSettings.judge.min_kappa` (0.6). Unlabelled rows are skipped.
    """
    rows = [r for r in read_labels(labelled_path) if r.label is not None]
    if not rows:
        raise ValueError(f"{labelled_path}: no labelled rows (fill in 'label' with 1-5)")
    verdicts = [judge.score(r.rubric, r.turns) for r in rows]
    items = tuple(
        CalibrationItem(id=r.id, human=float(r.label or 0.0), judge=v.score)
        for r, v in zip(rows, verdicts, strict=True)
    )
    human = [i.human >= pass_score for i in items]
    judged = [i.judge >= pass_score for i in items]
    return CalibrationReport(
        labels=str(labelled_path),
        judge_model=verdicts[0].model,
        prompt_version=verdicts[0].prompt_version,
        pass_score=pass_score,
        min_kappa=get_settings().judge.min_kappa if min_kappa is None else min_kappa,
        agreement=sum(h == j for h, j in zip(human, judged, strict=True)) / len(items),
        kappa=cohens_kappa(human, judged),
        items=items,
    )
