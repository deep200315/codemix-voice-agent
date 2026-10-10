"""Models with computed fields must reload from their own JSON."""

from datetime import UTC, datetime

from codemix.domain.asr_eval import AsrReport, AsrSliceMetrics, ErrorCounts
from codemix.domain.enums import StageName
from codemix.domain.evals import CaseResult, SuiteReport
from codemix.domain.trace import StageSpan, Trace


def test_trace_round_trip() -> None:
    t = Trace(trace_id="t", spans=(StageSpan(stage=StageName.ASR, ms=5.0),))
    assert '"total_ms"' in t.model_dump_json()
    assert Trace.model_validate_json(t.model_dump_json()) == t


def test_suite_report_round_trip() -> None:
    r = SuiteReport(
        suite="s", config_name="c", results=(CaseResult(case_id="a", success=True, turns=2),)
    )
    assert SuiteReport.model_validate_json(r.model_dump_json()) == r


def test_asr_report_round_trip() -> None:
    m = AsrSliceMetrics(
        n_utterances=1,
        audio_s=2.0,
        wer=0.5,
        wer_scoring=0.5,
        cer=0.1,
        errors=ErrorCounts(hits=1, substitutions=1, deletions=0, insertions=0),
    )
    r = AsrReport(
        config_name="c",
        model="m",
        manifest="x",
        created_at=datetime.now(UTC),
        decode_s=1.0,
        overall=m,
        slices={},
    )
    assert AsrReport.model_validate_json(r.model_dump_json()).rtf == 0.5
