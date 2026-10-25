from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from codemix.config.loader import load_pipeline_config
from codemix.domain.enums import Action, Emotion, Lang
from codemix.domain.reply import AgentReply
from codemix.domain.rollout import ShadowReport
from codemix.domain.traffic import TrafficRecord
from codemix.ops.shadow import DialogueAgent, reply_match, run_shadow, to_markdown
from codemix.services.pipeline.pipeline import Pipeline

MakeRecord = Callable[..., TrafficRecord]


class SpyTTS:
    sample_rate = 16_000

    def __init__(self) -> None:
        self.calls: list[str] = []

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        self.calls.append(text)
        return np.zeros(160, np.float32)


def _candidate(repo_root: Path) -> tuple[Pipeline, SpyTTS]:
    cfg = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    base = Pipeline.from_config(cfg, repo_root / "scenarios")
    spy = SpyTTS()
    return Pipeline(replace(base.components, tts=spy), base.scenario), spy


def test_shadow_scores_and_logs_but_never_speaks(repo_root: Path, make_record: MakeRecord) -> None:
    pipeline, spy = _candidate(repo_root)
    records = [
        make_record("meri salary late aayi hai", session_id="a"),
        make_record("kal tak de dunga", session_id="a"),
        make_record(None, session_id="b"),  # no speech: nothing to replay
    ]
    report = run_shadow(records, DialogueAgent.from_pipeline(pipeline), candidate_name="stub-v2")

    assert spy.calls == []
    assert len(report.turns) == 2 and report.skipped == 1
    assert all(t.candidate is not None and t.scores for t in report.turns)
    assert report.turns[0].logged == records[0].reply
    assert report.baseline == "baseline" and report.candidate == "stub-v2"
    assert pipeline.dialogue.session("shadow:a").turn_index == 4
    assert pipeline.dialogue.session("a").turns == ()  # live session state untouched

    pipeline.run(np.zeros(16_000, np.float32), 16_000, session_id="live")
    assert len(spy.calls) == 1  # the spy does see a real (non-shadow) turn


def test_candidate_errors_are_recorded_not_raised(make_record: MakeRecord) -> None:
    class Broken:
        def respond(self, session_id: str, caller_text: str) -> AgentReply:
            raise RuntimeError("schema parse failed")

    report = run_shadow([make_record()], Broken())
    assert report.errors == 1
    assert report.turns[0].error == "RuntimeError: schema parse failed"
    assert report.mean_scores == {}


def test_injected_scorer_and_side_by_side_markdown(make_record: MakeRecord) -> None:
    class Echo:
        def respond(self, session_id: str, caller_text: str) -> AgentReply:
            return AgentReply(text="Theek hai, kal tak.", action=Action.SCHEDULE_CALLBACK)

    calls: list[tuple[str, str]] = []

    def scorer(logged: AgentReply, candidate: AgentReply) -> dict[str, float]:
        calls.append((logged.text, candidate.text))
        return {"judge": 4.0}

    report = run_shadow([make_record(), make_record()], Echo(), scorer)
    assert len(calls) == 2 and report.mean_scores == {"judge": 4.0}
    assert ShadowReport.model_validate_json(report.model_dump_json()) == report
    md = to_markdown(report)
    assert "| caller | logged (baseline) | candidate | judge |" in md
    assert "Theek hai, kal tak. _(neutral, schedule_callback)_" in md


def test_reply_match() -> None:
    a = AgentReply(text="Kal tak payment kar dijiye", emotion=Emotion.FIRM)
    b = AgentReply(text="kal tak payment kijiye", emotion=Emotion.FIRM)
    scores = reply_match(a, b)
    assert scores["action_match"] == 1.0 and scores["emotion_match"] == 1.0
    assert 0.0 < scores["text_overlap"] < 1.0
    assert reply_match(a, a)["text_overlap"] == 1.0
