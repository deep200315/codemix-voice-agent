"""The demo's turn handler: caller audio (or typed text) in, everything the UI shows out.

No Gradio here.
"""

from dataclasses import dataclass, field

import numpy as np

from codemix.apps.demo.log import DemoLog
from codemix.apps.pipeline_cache import PipelineCache
from codemix.audio.io import TARGET_SR, float_to_pcm16, resample
from codemix.domain.reply import AgentReply
from codemix.domain.trace import Trace
from codemix.domain.transcript import Transcript
from codemix.evals.stage.latency import LATENCY_BUDGET_MS

GradioAudio = tuple[int, np.ndarray]  # what gr.Audio(type="numpy") hands over / accepts
LATENCY_HEADERS = ["stage", "ms", "cold / warm", "budget ms", "model"]


@dataclass(frozen=True)
class DemoTurn:
    status: str
    audio: GradioAudio | None = None
    transcript: str = ""
    reply: str = ""
    latency: list[list[str]] = field(default_factory=list)
    details: str = ""  # what the caller never sees: retrieval, route, guard, schema


def to_pipeline_audio(audio: GradioAudio) -> np.ndarray:
    """Any-dtype, mono or (samples, channels) audio -> mono float32 at 16 kHz."""
    sr, data = audio
    data = np.asarray(data)
    if np.issubdtype(data.dtype, np.integer):
        floats = data.astype(np.float32) / float(np.iinfo(data.dtype).max + 1)
    else:
        floats = data.astype(np.float32)
    if floats.ndim == 2:
        floats = floats.mean(axis=1)
    return resample(floats, sr, TARGET_SR)


def transcript_markdown(transcript: Transcript | None) -> str:
    if transcript is None:
        return "_No speech detected, so the agent asks the caller to repeat._"
    if transcript.audio_ms == 0:
        return f"**{transcript.text}**\n\ntyped (no ASR)"
    return (
        f"**{transcript.text}**\n\n"
        f"confidence {transcript.confidence:.2f} · {transcript.audio_ms} ms of speech"
    )


def reply_markdown(reply: AgentReply) -> str:
    cites = ", ".join(f"`{c}`" for c in reply.citations) or "none"
    return (
        f"**{reply.text}**\n\n"
        f"emotion `{reply.emotion}` · action `{reply.action}` · citations {cites}"
    )


_HIDDEN = {"emotion", "action", "audio_s"}  # already shown with the reply


def details_markdown(trace: Trace) -> str:
    """Per-stage attributes the reply panel doesn't show (chunk ids, route, guard, ...)."""
    lines = [f"trace `{trace.trace_id}`"]
    for span in trace.spans:
        attrs = {k: v for k, v in span.attributes.items() if k not in _HIDDEN}
        if attrs:
            shown = " · ".join(f"{k} `{v}`" for k, v in attrs.items() if v != "")
            lines.append(f"- **{span.stage}** {shown}")
    return "\n".join(lines)


def _budget(stage: str) -> str:
    budget = LATENCY_BUDGET_MS.get(stage)
    return f"{budget:.0f}" if budget is not None else "–"


def latency_rows(trace: Trace) -> list[list[str]]:
    """One row per stage plus a total; `cold` = first call of that stage in this process."""
    rows = [
        [
            str(s.stage),
            f"{s.ms:.1f}",
            "cold" if s.cold else "warm",
            _budget(s.stage),
            s.model_version or "",
        ]
        for s in trace.spans
    ]
    cold = "cold" if any(s.cold for s in trace.spans) else "warm"
    rows.append(["total", f"{trace.total_ms:.1f}", cold, _budget("total"), ""])
    return rows


def run_demo_turn(
    pipelines: PipelineCache,
    label: str,
    scenario: str | None,
    audio: GradioAudio | None,
    session_id: str,
    text: str = "",
    log: DemoLog | None = None,
) -> DemoTurn:
    """Never raises: failures (missing extras, bad audio, model errors) become the status.

    Typed `text` takes precedence over `audio` and skips VAD and ASR.
    """
    if audio is None and not text.strip():
        return DemoTurn(status="**Error:** record, upload or type a caller line first.")
    try:
        first_use = not pipelines.is_loaded(label, scenario)
        if text.strip():
            result = pipelines.run_text(label, text, session_id=session_id, scenario=scenario)
        else:
            assert audio is not None
            result = pipelines.run(
                label, to_pipeline_audio(audio), TARGET_SR, session_id=session_id, scenario=scenario
            )
    except Exception as e:  # shown in the UI instead of a stack trace
        return DemoTurn(status=f"**Error** ({label}): {type(e).__name__}: {e}")
    pcm = np.frombuffer(float_to_pcm16(result.audio), dtype="<i2")
    status = f"`{label}` · scenario `{scenario or pipelines.configs[label].scenario}`"
    status += f" · {result.trace.total_ms:.0f} ms"
    if first_use:
        status += " · models loaded on this first turn (load time not in the table)"
    if log is not None:
        try:
            caller = None if text.strip() or audio is None else to_pipeline_audio(audio)
            log.record(result, config_name=label, session_id=session_id, caller_audio=caller)
            status += f" · logged to `{log.log.path}`"
        except Exception as e:  # a full disk must not break the call
            status += f" · **not logged**: {type(e).__name__}: {e}"
    return DemoTurn(
        status=status,
        audio=(result.sample_rate, pcm),
        transcript=transcript_markdown(result.transcript),
        reply=reply_markdown(result.reply),
        latency=latency_rows(result.trace),
        details=details_markdown(result.trace),
    )
