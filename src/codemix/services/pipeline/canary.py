"""Canary rollout: a sticky per-session split between two pipelines, with automatic rollback.

A session's arm is a pure function of hash(salt, session_id) and the ratio, so every turn of
a call lands on the same pipeline, and raising the ratio only moves stable sessions onto the
candidate, never back. `alert_source()` is polled before each turn (keep it cheap: read a flag
or a cached check); once it names a firing alert the ratio drops to 0 and stays there.

After a rollback, calls that were on the candidate continue on the stable pipeline, which has
no dialogue state for them unless both pipelines share a session store.
"""

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np

from codemix.config.pipeline import PipelineConfig
from codemix.domain.rollout import CanaryRollback
from codemix.services.pipeline.pipeline import Pipeline, PipelineResult

AlertSource = Callable[[], str | None]  # the firing alert's description, or None


class Arm(StrEnum):
    STABLE = "stable"
    CANDIDATE = "candidate"


class PipelineLike(Protocol):
    def run(self, audio: np.ndarray, sr: int, *, session_id: str) -> PipelineResult: ...


def session_bucket(session_id: str, salt: str = "canary") -> float:
    """Uniform in [0, 1), stable across processes (unlike hash())."""
    digest = hashlib.sha256(f"{salt}:{session_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class CanaryRouter:
    def __init__(
        self,
        stable: PipelineLike,
        candidate: PipelineLike,
        ratio: float,
        *,
        alert_source: AlertSource | None = None,
        on_rollback: Callable[[CanaryRollback], None] | None = None,
        salt: str = "canary",
    ) -> None:
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"canary ratio must be in [0, 1], got {ratio}")
        self.stable = stable
        self.candidate = candidate
        self.ratio = ratio
        self.alert_source = alert_source
        self.on_rollback = on_rollback
        self.salt = salt
        self.rollbacks: list[CanaryRollback] = []
        self._lock = Lock()

    @classmethod
    def from_configs(
        cls,
        stable: PipelineConfig,
        candidate: PipelineConfig,
        scenarios_dir: str | Path = "scenarios",
        *,
        alert_source: AlertSource | None = None,
    ) -> "CanaryRouter":
        """The candidate config's `canary_ratio` sets the split."""
        return cls(
            Pipeline.from_config(stable, scenarios_dir),
            Pipeline.from_config(candidate, scenarios_dir),
            candidate.canary_ratio,
            alert_source=alert_source,
        )

    @property
    def rolled_back(self) -> bool:
        return bool(self.rollbacks)

    def assign(self, session_id: str) -> Arm:
        bucket = session_bucket(session_id, self.salt)
        return Arm.CANDIDATE if bucket < self.ratio else Arm.STABLE

    def rollback(self, reason: str) -> CanaryRollback | None:
        """Send all traffic to stable; None if there was no candidate traffic left to stop."""
        with self._lock:
            if self.ratio == 0.0:
                return None
            event = CanaryRollback(ts=datetime.now(UTC), reason=reason, previous_ratio=self.ratio)
            self.ratio = 0.0
            self.rollbacks.append(event)
        if self.on_rollback is not None:
            self.on_rollback(event)
        return event

    def check_alerts(self) -> CanaryRollback | None:
        if self.ratio == 0.0 or self.alert_source is None:
            return None
        reason = self.alert_source()
        return self.rollback(reason) if reason else None

    def run_arm(self, audio: np.ndarray, sr: int, *, session_id: str) -> tuple[Arm, PipelineResult]:
        """Like `run`, plus which arm served the turn (log it with the traffic record)."""
        self.check_alerts()
        arm = self.assign(session_id)
        pipeline = self.candidate if arm is Arm.CANDIDATE else self.stable
        return arm, pipeline.run(audio, sr, session_id=session_id)

    def run(self, audio: np.ndarray, sr: int, *, session_id: str) -> PipelineResult:
        return self.run_arm(audio, sr, session_id=session_id)[1]
