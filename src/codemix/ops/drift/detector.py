"""Window vs reference: PSI per scalar/categorical feature, MMD on turn embeddings (Task 17).

Review Focus #8 is "alerts fire on noise or never fire". Two guards against noise: a feature
with fewer than `min_samples` values on either side is skipped, since with no drift at all PSI
still averages about (bins - 1) * (1/n_ref + 1/n_cur) (~0.05 at 200 vs 1000 turns, ~0.2 at
50), and the embedding alert is a permutation-test p-value rather than a raw distance.
"""

from collections.abc import Iterable
from datetime import UTC, datetime

import numpy as np

from codemix.domain.drift import (
    DriftAlert,
    DriftLevel,
    DriftReport,
    FeatureDrift,
    FeatureReference,
    ReferenceWindow,
)
from codemix.ops.drift.features import EmbedFn, FeatureWindow, extract_features, sample_rows
from codemix.ops.drift.mmd import mmd_test
from codemix.ops.drift.psi import bin_proportions, category_proportions, psi_from_proportions
from codemix.ops.drift.sources import TurnSource
from codemix.ops.drift.thresholds import DriftThresholds

EMBEDDING = "embedding"


def _window_proportions(ref: FeatureReference, w: FeatureWindow) -> tuple[np.ndarray, int]:
    if ref.kind == "scalar":
        values = w.scalars.get(ref.name, np.empty(0))
        return bin_proportions(values, ref.edges), int(values.size)
    cats = w.categoricals.get(ref.name, [])
    return category_proportions(cats, ref.categories), len(cats)


class DriftDetector:
    def __init__(
        self,
        reference: ReferenceWindow,
        thresholds: DriftThresholds | None = None,
        *,
        embed: EmbedFn | None = None,
    ) -> None:
        self.reference = reference
        self.thresholds = thresholds or DriftThresholds()
        self.embed = embed

    def check(self, window: Iterable[TurnSource] | FeatureWindow) -> list[DriftAlert]:
        return list(self.report(window).alerts)

    def report(
        self,
        window: Iterable[TurnSource] | FeatureWindow,
        *,
        reference_name: str = "",
        window_name: str = "",
    ) -> DriftReport:
        th = self.thresholds
        w = (
            window
            if isinstance(window, FeatureWindow)
            else extract_features(
                window, embed=self.embed, max_embeddings=th.max_embeddings, seed=th.seed
            )
        )
        stats: list[FeatureDrift] = []
        alerts: list[DriftAlert] = []
        skipped: dict[str, str] = {}
        for name, ref in self.reference.features.items():
            cur, n = _window_proportions(ref, w)
            if min(n, ref.n) < th.min_samples:
                skipped[name] = f"{n} window / {ref.n} reference values (< {th.min_samples})"
                continue
            value = psi_from_proportions(ref.proportions, cur)
            stats.append(
                FeatureDrift(
                    feature=name, statistic="psi", value=value, n_reference=ref.n, n_window=n
                )
            )
            if (alert := self._psi_alert(name, value)) is not None:
                alerts.append(alert)
        stat, alert, why = self._embedding_drift(w)
        stats += [stat] if stat else []
        alerts += [alert] if alert else []
        if why:
            skipped[EMBEDDING] = why
        return DriftReport(
            created_at=datetime.now(UTC),
            reference=reference_name or self.reference.source,
            window=window_name,
            n_turns=w.n_turns,
            stats=tuple(stats),
            alerts=tuple(alerts),
            skipped=skipped,
        )

    def _psi_alert(self, name: str, value: float) -> DriftAlert | None:
        th = self.thresholds
        level: DriftLevel
        if value > th.psi_alert:
            level, threshold = "alert", th.psi_alert
        elif value > th.psi_warn:
            level, threshold = "warn", th.psi_warn
        else:
            return None
        return DriftAlert(
            feature=name,
            statistic="psi",
            level=level,
            value=value,
            threshold=threshold,
            message=f"{name}: PSI {value:.3f} > {threshold}",
        )

    def _embedding_drift(
        self, w: FeatureWindow
    ) -> tuple[FeatureDrift | None, DriftAlert | None, str | None]:
        th = self.thresholds
        ref = np.asarray(self.reference.embeddings, dtype=float)
        if not len(ref):
            return None, None, "reference has no embeddings"
        if w.embeddings is None:
            return None, None, "window has no embeddings (no embed fn)"
        cur = sample_rows(w.embeddings, th.max_embeddings, th.seed)
        if min(len(cur), len(ref)) < th.min_embeddings:
            return None, None, f"{len(cur)} window / {len(ref)} reference (< {th.min_embeddings})"
        if cur.shape[1] != ref.shape[1]:
            raise ValueError(f"embedding dim {cur.shape[1]} != reference dim {ref.shape[1]}")
        res = mmd_test(ref, cur, n_permutations=th.n_permutations, seed=th.seed)
        stat = FeatureDrift(
            feature=EMBEDDING,
            statistic="mmd",
            value=res.mmd2,
            p_value=res.p_value,
            n_reference=len(ref),
            n_window=len(cur),
        )
        if res.p_value >= th.mmd_p_value:
            return stat, None, None
        alert = DriftAlert(
            feature=EMBEDDING,
            statistic="mmd",
            level="alert",
            value=res.mmd2,
            threshold=th.mmd_p_value,
            p_value=res.p_value,
            message=f"{EMBEDDING}: MMD² {res.mmd2:.4f}, p {res.p_value:.4f} < {th.mmd_p_value}",
        )
        return stat, alert, None


def alert_reason(alerts: Iterable[DriftAlert]) -> str | None:
    """Alert-level messages joined, or None; adapts a detector to `CanaryRouter(alert_source=)`."""
    messages = [a.message for a in alerts if a.level == "alert"]
    return "; ".join(messages) if messages else None
