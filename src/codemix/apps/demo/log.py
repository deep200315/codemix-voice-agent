"""Every demo turn, logged in full: the traffic record (with its trace) and both audio clips.

Layout under the log root (default data/traffic/demo, gitignored):

    turns.jsonl                                one TrafficRecord per line
    audio/<session_id>/<trace_id>-caller.wav   what the caller said (spoken turns only)
    audio/<session_id>/<trace_id>-agent.wav    what the agent said back

The record holds what the UI shows (transcript, reply, emotion, action, citations, per-stage
latency) and what it doesn't (retrieved chunk ids and scores, route and reason, intent, guard
violations, schema errors, model versions), so the same file feeds drift and shadow replay.
"""

from pathlib import Path

import numpy as np

from codemix.audio.io import TARGET_SR, write_wav
from codemix.domain.traffic import TrafficRecord
from codemix.services.pipeline.pipeline import PipelineResult
from codemix.services.pipeline.traffic_log import TrafficLog, record_from_result

LOG_NAME = "turns.jsonl"


class DemoLog:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.log = TrafficLog(self.root / LOG_NAME)

    def record(
        self,
        result: PipelineResult,
        *,
        config_name: str,
        session_id: str,
        caller_audio: np.ndarray | None = None,
    ) -> TrafficRecord:
        """Write the clips, append the record; `caller_audio` is 16 kHz mono (None if typed)."""
        stem = self.root / "audio" / session_id / result.trace.trace_id
        caller_ref = None
        if caller_audio is not None:
            caller_ref = self._ref(write_wav(f"{stem}-caller.wav", caller_audio, TARGET_SR))
        reply_ref = self._ref(write_wav(f"{stem}-agent.wav", result.audio, result.sample_rate))
        rec = record_from_result(
            result, session_id, config_name, audio_ref=caller_ref, reply_audio_ref=reply_ref
        )
        self.log.append(rec)
        return rec

    def _ref(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()
