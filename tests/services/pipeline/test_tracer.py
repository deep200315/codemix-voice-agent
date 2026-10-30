import time

import pytest

from codemix.domain.enums import StageName
from codemix.services.pipeline.tracer import Tracer


def test_records_per_stage_ms_and_flags_first_call_cold() -> None:
    tracer = Tracer({StageName.ASR: "whisper:small"})
    first = tracer.trace("t1")
    with first.stage(StageName.ASR) as span:
        time.sleep(0.01)
        span.set("confidence", 0.9)
    with first.stage(StageName.LLM):
        pass
    t1 = first.build()

    second = tracer.trace("t2")
    with second.stage(StageName.ASR):
        pass
    t2 = second.build()

    asr1 = t1.span(StageName.ASR)
    assert asr1 is not None
    assert asr1.ms >= 10.0
    assert asr1.cold is True
    assert asr1.model_version == "whisper:small"
    assert asr1.attributes == {"confidence": 0.9}
    llm1 = t1.span(StageName.LLM)
    assert llm1 is not None and llm1.cold is True and llm1.model_version is None
    asr2 = t2.span(StageName.ASR)
    assert asr2 is not None and asr2.cold is False
    assert t1.trace_id == "t1" and t1.total_ms == pytest.approx(asr1.ms + llm1.ms)


def test_cold_is_per_tracer() -> None:
    for tracer in (Tracer(), Tracer()):
        rec = tracer.trace()
        with rec.stage(StageName.TTS):
            pass
        span = rec.build().span(StageName.TTS)
        assert span is not None and span.cold


def test_elapsed_ms_marks_a_moment_inside_the_stage() -> None:
    rec = Tracer().trace()
    with rec.stage(StageName.TTS) as span:
        time.sleep(0.01)
        span.set("first_audio_ms", span.elapsed_ms())
        time.sleep(0.01)
    tts = rec.build().span(StageName.TTS)
    assert tts is not None
    first = tts.attributes["first_audio_ms"]
    assert isinstance(first, float) and 10.0 <= first < tts.ms


def test_span_recorded_when_stage_raises() -> None:
    rec = Tracer().trace()
    with pytest.raises(RuntimeError), rec.stage(StageName.LLM):
        raise RuntimeError("boom")
    assert rec.build().span(StageName.LLM) is not None
