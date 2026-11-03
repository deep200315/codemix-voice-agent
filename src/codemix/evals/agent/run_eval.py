"""`codemix eval-agent`: build the agent, simulator and judge, run suites, write results.

Simulator and judge models are served by any OpenAI-compatible endpoint (`llm_base_url`).
If hand labels are given, the judge is calibrated first and the run refuses to publish when
κ is below `AppSettings.judge.min_kappa` (plan.md §7.4). With `rescore`, nothing is simulated:
the run's newest saved conversations are scored again and its report is rewritten in place.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from codemix.components.factory import build_asr, build_tts
from codemix.components.llm.chat_llm import ChatFn
from codemix.config.loader import load_pipeline_config, load_scenario
from codemix.config.scenario import ScenarioConfig
from codemix.config.settings import AppSettings
from codemix.domain.agent_eval import Conversation, ConversationLog
from codemix.domain.evals import CaseResult, EvalMode, SuiteReport
from codemix.evals.agent.agent import build_agent
from codemix.evals.agent.calibrate import calibrate
from codemix.evals.agent.chat import remote_chat_fn
from codemix.evals.agent.judge import PROMPTS, LLMJudge
from codemix.evals.agent.labelling import export_for_labelling
from codemix.evals.agent.report import to_markdown
from codemix.evals.agent.rubrics import COMPLIANCE
from codemix.evals.agent.runner_audio import AudioChannel
from codemix.evals.agent.runner_text import OnCase, rescore_suite, run_suite
from codemix.evals.agent.scoring import ScoringOptions
from codemix.evals.agent.simulator import caller_factory
from codemix.evals.agent.simulator_prompt import COLLECTIONS, CallFrame
from codemix.evals.agent.suite_loader import load_suite
from codemix.evals.report import write_markdown, write_result

DEFAULT_LLM_BASE_URL = "http://127.0.0.1:8080/v1"  # mlx_lm.server; exo is :52415/v1
ChatFactory = Callable[[str], ChatFn]


class CalibrationGateError(RuntimeError):
    """The judge disagrees with the hand labels too much to publish its numbers."""


@dataclass(frozen=True)
class AgentEvalOptions:
    suites: tuple[Path, ...]
    config: Path
    mode: EvalMode = "text"
    simulator_model: str | None = None
    judge_model: str | None = None
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    api_key_env: str | None = None
    judge_labels: Path | None = None
    judge_compliance: bool = False
    export_labels: Path | None = None
    parallel: int = 1
    limit: int | None = None
    snr_db: float | None = 15.0
    seed: int = 0
    name: str | None = None
    rescore: bool = False  # score the saved conversations again instead of simulating


def judge_prompt_version(scenario: ScenarioConfig, settings: AppSettings) -> str:
    """The scenario's pinned judge prompt, else the settings'; v1 only fits collections.

    v1 names Priya of Sahaj Finance, so a pack with another agent or organisation must pin a
    version that takes them from its call frame (v2).
    """
    version = scenario.call.judge_prompt_version or settings.judge.prompt_version
    if version not in PROMPTS:
        raise ValueError(f"unknown judge prompt {version!r}; known: {sorted(PROMPTS)}")
    named = "{agent}" in PROMPTS[version]
    if not named and CallFrame.of(scenario).names != COLLECTIONS.names:
        raise ValueError(
            f"judge prompt {version} is written for {COLLECTIONS.agent} of "
            f"{COLLECTIONS.call.organisation}; set call.judge_prompt_version: v2 in the "
            f"{scenario.name!r} scenario"
        )
    return version


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")


def run_agent_eval(
    opts: AgentEvalOptions,
    settings: AppSettings,
    *,
    chat_factory: ChatFactory | None = None,
    echo: Callable[[str], None] = print,
) -> list[Path]:
    """Run every suite; returns the markdown reports written under `results_dir`."""
    cfg = load_pipeline_config(opts.config)
    scenario = load_scenario(cfg.scenario, settings.scenarios_dir)
    cases = [c for path in opts.suites for c in load_suite(path)[: opts.limit]]
    unscripted = sum(not c.script for c in cases)
    if unscripted and opts.simulator_model is None and not opts.rescore:
        raise ValueError(f"{unscripted} cases need a caller simulator: pass --simulator-model")

    def chat(model: str) -> ChatFn:
        if chat_factory is not None:
            return chat_factory(model)
        return remote_chat_fn(opts.llm_base_url, model, api_key_env=opts.api_key_env)

    frame = CallFrame.of(scenario)
    judge = None
    kappa = None
    if opts.judge_model is not None:
        version = judge_prompt_version(scenario, settings)
        judge = LLMJudge(
            chat(opts.judge_model), model_name=opts.judge_model, prompt_version=version, frame=frame
        )
        if opts.judge_labels is not None:
            cal = calibrate(judge, opts.judge_labels, min_kappa=settings.judge.min_kappa)
            write_result(cal, f"judge_calibration_{_slug(opts.judge_model)}", settings.results_dir)
            echo(f"judge κ = {cal.kappa:.3f} on {cal.n} labels (gate ≥ {cal.min_kappa})")
            if not cal.gate:
                raise CalibrationGateError(
                    f"judge κ {cal.kappa:.3f} < {cal.min_kappa}: refusing to publish metrics"
                )
            kappa = cal.kappa
        else:
            echo("judge is not calibrated (no --judge-labels): its numbers are provisional")

    scoring = ScoringOptions(
        forbidden=scenario.forbidden_phrases,
        judge=judge,
        judge_compliance=opts.judge_compliance,
        compliance_rubric=scenario.call.compliance_rubric or COMPLIANCE,
    )
    if opts.rescore:
        return _rescore(opts, settings, cfg.name, scoring, kappa, echo)
    agent = build_agent(cfg, settings.scenarios_dir)
    channel = None
    if opts.mode == "audio":
        tts, asr = build_tts(cfg.tts), build_asr(cfg.asr)
        channel = AudioChannel(tts, asr, snr_db=opts.snr_db, seed=opts.seed)
    written: list[Path] = []
    conversations: list[Conversation] = []
    for path in opts.suites:
        convs: list[Conversation] = []
        report = run_suite(
            path,
            agent,
            caller_factory(
                chat(opts.simulator_model) if opts.simulator_model else None, frame=frame
            ),
            mode=opts.mode,
            parallel=opts.parallel,
            channel=channel,
            scoring=scoring,
            config_name=cfg.name,
            simulator_model=opts.simulator_model,
            limit=opts.limit,
            on_case=_collect(convs, echo),
        ).model_copy(update={"judge_kappa": kappa})
        name = _run_name(opts, report.suite, cfg.name)
        day = report.created_at.date() if report.created_at else None
        write_result(report, name, settings.results_dir, day=day)
        written.append(write_markdown(to_markdown(report), name, settings.results_dir, day=day))
        log = ConversationLog(suite=report.suite, conversations=tuple(convs))
        write_result(log, f"{name}_conversations", settings.results_dir, day=day, raw=True)
        conversations += convs
    if opts.export_labels is not None:
        out = export_for_labelling(conversations, opts.export_labels, cases=cases)
        echo(f"{len(conversations)} conversations to label -> {out}")
    return written


def _run_name(opts: AgentEvalOptions, suite: str, config_name: str) -> str:
    if opts.name:
        return f"{opts.name}_{suite}" if len(opts.suites) > 1 else opts.name
    return f"agent_{suite}_{config_name}_{opts.mode}"


def _rescore(
    opts: AgentEvalOptions,
    settings: AppSettings,
    config_name: str,
    scoring: ScoringOptions,
    kappa: float | None,
    echo: Callable[[str], None],
) -> list[Path]:
    """Each suite's newest saved conversations, scored again; the report keeps its date."""
    written: list[Path] = []
    for path in opts.suites:
        name = _run_name(opts, Path(path).stem, config_name)
        saved = sorted(Path(settings.results_dir).glob(f"*/raw/{name}_conversations.json"))
        if not saved:
            raise ValueError(f"no saved conversations for {name!r} under {settings.results_dir}")
        log = ConversationLog.model_validate_json(saved[-1].read_text(encoding="utf-8"))
        day_dir = saved[-1].parent.parent
        old = day_dir / f"{name}.json"
        prior = SuiteReport.model_validate_json(old.read_text("utf-8")) if old.exists() else None
        report = rescore_suite(
            path,
            log.conversations,
            scoring=scoring,
            config_name=config_name,
            simulator_model=prior.simulator_model if prior else None,
            mode=opts.mode,
        ).model_copy(update={"judge_kappa": kappa})
        day = date.fromisoformat(day_dir.name)
        write_result(report, name, settings.results_dir, day=day)
        written.append(write_markdown(to_markdown(report), name, settings.results_dir, day=day))
        echo(f"rescored {len(report.results)} saved conversations -> {written[-1]}")
    return written


def _collect(convs: list[Conversation], echo: Callable[[str], None]) -> OnCase:
    def on_case(conv: Conversation, result: CaseResult) -> None:
        convs.append(conv)
        echo(f"  {'PASS' if result.success else 'FAIL'} {result.case_id} ({result.turns} turns)")

    return on_case
