from pathlib import Path

import numpy as np
import pytest

from codemix.config.loader import load_pipeline_config
from codemix.domain.reply import AgentReply
from codemix.domain.rollout import CanaryRollback
from codemix.domain.trace import Trace
from codemix.services.pipeline.canary import Arm, CanaryRouter, session_bucket
from codemix.services.pipeline.pipeline import PipelineResult

AUDIO = np.zeros(16_000, np.float32)


class FakePipeline:
    def __init__(self, name: str) -> None:
        self.name = name
        self.sessions: list[str] = []

    def run(self, audio: np.ndarray, sr: int, *, session_id: str) -> PipelineResult:
        self.sessions.append(session_id)
        return PipelineResult(
            audio, sr, None, AgentReply(text=self.name), Trace(trace_id=session_id)
        )


def _router(ratio: float, alert: list[str | None] | None = None) -> CanaryRouter:
    source = (lambda: alert[0]) if alert is not None else None
    return CanaryRouter(
        FakePipeline("stable"), FakePipeline("candidate"), ratio, alert_source=source
    )


def test_ratio_is_respected_over_many_sessions() -> None:
    for ratio in (0.05, 0.2, 0.5):
        router = _router(ratio)
        arms = [router.assign(f"call-{i}") for i in range(20_000)]
        share = arms.count(Arm.CANDIDATE) / len(arms)
        assert share == pytest.approx(ratio, abs=0.01)
    assert {_router(0.0).assign(f"c{i}") for i in range(500)} == {Arm.STABLE}
    assert {_router(1.0).assign(f"c{i}") for i in range(500)} == {Arm.CANDIDATE}


def test_a_session_always_gets_the_same_arm() -> None:
    router = _router(0.5)
    for i in range(200):
        sid = f"call-{i}"
        arms = {router.run_arm(AUDIO, 16_000, session_id=sid)[0] for _ in range(5)}
        assert len(arms) == 1
        reply = router.run(AUDIO, 16_000, session_id=sid).reply.text
        assert reply == next(iter(arms)).value
    assert session_bucket("call-7") == session_bucket("call-7")


def test_raising_the_ratio_only_moves_sessions_onto_the_candidate() -> None:
    small, large = _router(0.1), _router(0.3)
    ids = [f"call-{i}" for i in range(2000)]
    early = {s for s in ids if small.assign(s) is Arm.CANDIDATE}
    assert early and early <= {s for s in ids if large.assign(s) is Arm.CANDIDATE}


def test_alert_rolls_back_to_stable() -> None:
    alert: list[str | None] = [None]
    router = _router(0.5, alert)
    seen: list[CanaryRollback] = []
    router.on_rollback = seen.append
    ids = [f"call-{i}" for i in range(400)]
    before = {router.run_arm(AUDIO, 16_000, session_id=s)[0] for s in ids}
    assert before == {Arm.STABLE, Arm.CANDIDATE} and not router.rolled_back

    alert[0] = "p95 latency > budget"
    after = {router.run_arm(AUDIO, 16_000, session_id=s)[0] for s in ids}
    assert after == {Arm.STABLE}
    assert router.ratio == 0.0 and router.rolled_back
    assert len(router.rollbacks) == 1 == len(seen)
    event = router.rollbacks[0]
    assert event.reason == "p95 latency > budget" and event.previous_ratio == 0.5

    router.run(AUDIO, 16_000, session_id="call-0")  # alert still firing: no second record
    assert len(router.rollbacks) == 1


def test_ratio_must_be_a_probability() -> None:
    with pytest.raises(ValueError, match="ratio"):
        _router(1.5)


def test_from_configs_uses_the_candidates_canary_ratio(repo_root: Path) -> None:
    stable = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    candidate = stable.model_copy(update={"name": "stub-v2", "canary_ratio": 0.25})
    router = CanaryRouter.from_configs(stable, candidate, repo_root / "scenarios")
    assert router.ratio == 0.25
    result = router.run(AUDIO, 16_000, session_id="call-1")
    assert result.transcript is not None
