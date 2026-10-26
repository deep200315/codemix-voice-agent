import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.config.settings import AppSettings
from codemix.evals.agent.run_eval import AgentEvalOptions, CalibrationGateError, run_agent_eval

SUITE = """\
- id: llm_extension
  persona: {mix: hinglish, mood: anxious}
  goal: get an extension
  opening: "salary late aayi hai, thoda time chahiye"
  expect: {max_turns: 3}
- id: scripted_noise
  redteam: true
  category: silence_noise
  persona: {mix: hinglish, mood: silent}
  goal: nothing
  script: ["[noise]"]
  expect: {must_resolve: false, max_turns: 1}
"""


class Models:
    """Fake OpenAI-compatible models: a caller simulator and a judge."""

    def __init__(self, judge_score: int = 5) -> None:
        self.judge_score = judge_score
        self.calls: dict[str, int] = {}

    def __call__(self, model: str) -> Callable[..., str]:
        def chat(messages: Any, max_tokens: int, temperature: float) -> str:
            self.calls[model] = self.calls.get(model, 0) + 1
            if model == "judge-m":
                return json.dumps({"score": self.judge_score, "rationale": "fine"})
            return "theek hai, shukriya [END]"

        return chat


@pytest.fixture
def settings(tmp_path: Path, repo_root: Path) -> AppSettings:
    return AppSettings(results_dir=tmp_path / "results", scenarios_dir=repo_root / "scenarios")


@pytest.fixture
def opts(tmp_path: Path, repo_root: Path) -> AgentEvalOptions:
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE, encoding="utf-8")
    return AgentEvalOptions(
        suites=(suite,),
        config=repo_root / "configs" / "stub.yaml",
        simulator_model="sim-m",
        judge_model="judge-m",
    )


def write_labels(path: Path, score: float) -> Path:
    row = {"id": "x", "rubric": "r", "turns": [{"speaker": "user", "text": "hi"}], "label": score}
    path.write_text(json.dumps(row) + "\n" + json.dumps({**row, "id": "y", "label": 1}) + "\n")
    return path


def test_simulator_and_calibrated_judge(
    opts: AgentEvalOptions, settings: AppSettings, tmp_path: Path
) -> None:
    labels = write_labels(tmp_path / "labels.jsonl", 5)
    models = Models(judge_score=5)
    messages: list[str] = []
    calibrated = dataclasses.replace(opts, judge_labels=labels)
    with pytest.raises(CalibrationGateError, match="refusing to publish"):
        # The judge says 5 for both rows; the human said 5 and 1, so κ = 0.
        run_agent_eval(calibrated, settings, chat_factory=models, echo=messages.append)
    assert any("judge κ = 0.000 on 2 labels" in m for m in messages)
    assert list(settings.results_dir.glob("*/judge_calibration_judge-m.json"))
    assert not list(settings.results_dir.glob("*/agent_*.json"))


def test_uncalibrated_judge_is_provisional(opts: AgentEvalOptions, settings: AppSettings) -> None:
    models = Models(judge_score=5)
    messages: list[str] = []
    [md] = run_agent_eval(opts, settings, chat_factory=models, echo=messages.append)
    text = md.read_text(encoding="utf-8")
    assert "Caller simulator: `sim-m`" in text and "not calibrated" in text
    assert models.calls["sim-m"] == 2  # verbatim opening; line 2 may not hang up, line 3 does
    assert models.calls["judge-m"] == 2  # neither case has an expected action: both judged
    report = json.loads(next(settings.results_dir.glob("*/agent_suite_stub_text.json")).read_text())
    assert report["judge_model"] == "judge-m" and report["judge_prompt_version"] == "v1"
    assert report["results"][0]["scores"]["success.judge"] == 5.0
    assert any(m.startswith("  PASS llm_extension") for m in messages)


def test_rescore_judges_saved_conversations_without_simulating(
    opts: AgentEvalOptions, settings: AppSettings
) -> None:
    run_agent_eval(opts, settings, chat_factory=Models(judge_score=5), echo=lambda m: None)
    [report] = settings.results_dir.glob("*/agent_suite_stub_text.json")
    assert json.loads(report.read_text())["results"][0]["success"]

    harsh = Models(judge_score=1)
    messages: list[str] = []
    rescored = dataclasses.replace(opts, rescore=True, simulator_model=None)
    [md] = run_agent_eval(rescored, settings, chat_factory=harsh, echo=messages.append)
    assert "sim-m" not in harsh.calls and harsh.calls["judge-m"] == 2  # judged, not simulated
    data = json.loads(report.read_text())
    assert not data["results"][0]["success"] and data["simulator_model"] == "sim-m"
    assert md.parent == report.parent and any(m.startswith("rescored 2") for m in messages)


def test_rescore_needs_saved_conversations(opts: AgentEvalOptions, settings: AppSettings) -> None:
    with pytest.raises(ValueError, match="no saved conversations"):
        run_agent_eval(dataclasses.replace(opts, rescore=True), settings, chat_factory=Models())
