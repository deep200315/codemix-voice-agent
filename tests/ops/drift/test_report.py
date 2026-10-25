from datetime import UTC, datetime

from codemix.domain.drift import DriftAlert, DriftReport, FeatureDrift
from codemix.ops.drift.report import to_markdown


def test_markdown_marks_alerting_features() -> None:
    report = DriftReport(
        created_at=datetime(2026, 10, 25, tzinfo=UTC),
        reference="ref.json",
        window="traffic.jsonl",
        n_turns=500,
        stats=(
            FeatureDrift(
                feature="indic_share", statistic="psi", value=0.5, n_reference=1000, n_window=500
            ),
            FeatureDrift(
                feature="embedding",
                statistic="mmd",
                value=0.001,
                p_value=0.4,
                n_reference=256,
                n_window=256,
            ),
        ),
        alerts=(
            DriftAlert(
                feature="indic_share",
                statistic="psi",
                level="alert",
                value=0.5,
                threshold=0.2,
                message="indic_share: PSI 0.500 > 0.2",
            ),
        ),
        skipped={"latency_ms": "12 window values"},
    )
    md = to_markdown(report)
    assert "Status: **ALERT**" in md
    assert "| indic_share | psi | 0.5000 | - | 1000 | 500 | alert |" in md
    assert "| embedding | mmd | 0.0010 | 0.4000 | 256 | 256 | ok |" in md
    assert "- latency_ms: 12 window values" in md
    assert report.alerting
