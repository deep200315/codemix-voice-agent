"""Review Focus #8: a shifted batch must alert, a same-distribution batch must not."""

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from codemix.domain.enums import Lang
from codemix.domain.traffic import TrafficRecord
from codemix.ops.drift.detector import DriftDetector, alert_reason
from codemix.ops.drift.features import build_reference
from codemix.ops.drift.thresholds import DriftThresholds

MakeRecord = Callable[..., TrafficRecord]

HINDI = ("kal", "paisa", "abhi", "nahi", "theek", "mahine", "karunga", "bahut", "jaldi", "pakka")
ENGLISH = ("payment", "salary", "bank", "late", "amount", "transfer", "account", "please")


def _batch(
    make_record: MakeRecord,
    seed: int,
    n: int,
    *,
    hindi_share: float = 0.8,
    hi_en_share: float = 1.0,
) -> list[TrafficRecord]:
    """Ten-word utterances; each word is Hindi with probability `hindi_share`."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        words = [
            str(rng.choice(HINDI)) if rng.random() < hindi_share else str(rng.choice(ENGLISH))
            for _ in range(10)
        ]
        out.append(
            make_record(
                " ".join(words),
                session_id=f"s{seed}-{i}",
                confidence=float(rng.beta(8, 2)),
                latency_ms=float(rng.normal(900, 100)),
                lang=Lang.HI_EN if rng.random() < hi_en_share else Lang.TE_EN,
            )
        )
    return out


def test_language_mix_shift_80_20_to_40_60_alerts(make_record: MakeRecord) -> None:
    detector = DriftDetector(build_reference(_batch(make_record, 0, 1000)))
    alerts = detector.check(_batch(make_record, 1, 500, hindi_share=0.4))
    indic = [a for a in alerts if a.feature == "indic_share"]
    assert indic and indic[0].level == "alert" and indic[0].statistic == "psi"
    assert indic[0].value > 0.2


def test_session_language_split_80_20_to_40_60_alerts(make_record: MakeRecord) -> None:
    detector = DriftDetector(build_reference(_batch(make_record, 0, 1000, hi_en_share=0.8)))
    alerts = detector.check(_batch(make_record, 1, 500, hi_en_share=0.4))
    assert [a.level for a in alerts if a.feature == "lang"] == ["alert"]


def test_resampled_same_distribution_batch_raises_nothing(make_record: MakeRecord) -> None:
    detector = DriftDetector(build_reference(_batch(make_record, 0, 1000, hi_en_share=0.8)))
    for seed in (1, 2, 3):
        assert detector.check(_batch(make_record, seed, 500, hi_en_share=0.8)) == []


def _vector_embed(table: dict[str, np.ndarray]) -> Callable[[Sequence[str]], np.ndarray]:
    def embed(texts: Sequence[str]) -> np.ndarray:
        return np.stack([table[t] for t in texts])

    return embed


def _embedded(
    make_record: MakeRecord, seed: int, n: int, shift: float
) -> tuple[list[TrafficRecord], dict[str, np.ndarray]]:
    """Identical scalar features; only the (fake) turn embeddings differ."""
    vecs = np.random.default_rng(seed).normal(shift, 1.0, size=(n, 16))
    texts = [f"utt {seed} {i}" for i in range(n)]
    records = [make_record(t, session_id=t) for t in texts]
    return records, dict(zip(texts, vecs, strict=True))


def test_embedding_shift_triggers_mmd_only(make_record: MakeRecord) -> None:
    ref_records, table = _embedded(make_record, 0, 300, 0.0)
    shifted, t1 = _embedded(make_record, 1, 300, 0.4)
    same, t2 = _embedded(make_record, 2, 300, 0.0)
    embed = _vector_embed({**table, **t1, **t2})
    detector = DriftDetector(build_reference(ref_records, embed=embed, embedder="toy"), embed=embed)

    alerts = detector.check(shifted)
    assert [(a.feature, a.statistic, a.level) for a in alerts] == [("embedding", "mmd", "alert")]
    assert alerts[0].p_value is not None and alerts[0].p_value < 0.01
    assert detector.check(same) == []


def test_psi_between_warn_and_alert_warns(make_record: MakeRecord) -> None:
    ref = build_reference(_batch(make_record, 0, 1000, hi_en_share=0.8))
    alerts = DriftDetector(ref).check(_batch(make_record, 1, 1000, hi_en_share=0.62))
    lang = next(a for a in alerts if a.feature == "lang")
    assert lang.level == "warn" and 0.1 < lang.value <= 0.2
    assert alert_reason(alerts) is None


def test_small_windows_are_skipped_not_alerted(make_record: MakeRecord) -> None:
    detector = DriftDetector(build_reference(_batch(make_record, 0, 1000)))
    report = detector.report(_batch(make_record, 1, 50, hindi_share=0.1))
    assert report.alerts == ()
    assert "indic_share" in report.skipped
    loose = DriftDetector(detector.reference, DriftThresholds(min_samples=20))
    reason = alert_reason(loose.check(_batch(make_record, 1, 50, hindi_share=0.1)))
    assert reason is not None and "indic_share" in reason


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="psi_warn"):
        DriftThresholds(psi_warn=0.3, psi_alert=0.2)
