from pathlib import Path
from typing import Any

import pytest

from codemix.components.llm.reply_parser import ParseResult
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.components.stubs.llm import StubLLM
from codemix.config.stages import StubLLMConfig
from codemix.domain.dialogue_eval import DialogueReport
from codemix.domain.synth import SynthRow
from codemix.evals.stage.dialogue import evaluate_dialogue
from codemix.evals.stage.dialogue_progress import DialogueProgressLog


def _run(llm: Any, rows: list[SynthRow], prompt: ScenarioPrompt, **kw: Any) -> DialogueReport:
    retriever = kw.pop("retriever")
    return evaluate_dialogue(llm, rows, prompt, retriever, k=2, config_name="t", **kw)


def test_scores_a_hand_checked_run(
    scripted: Any,
    outputs: list[ParseResult],
    rows: list[SynthRow],
    prompt: ScenarioPrompt,
    retriever: Any,
    clock: Any,
) -> None:
    llm = scripted(outputs)
    report = _run(llm, rows, prompt, retriever=retriever, clock=clock)
    assert llm.calls[0] == (rows[0].history, ("already_paid#1", "extension_policy#0"))
    o = report.overall
    assert o.n_rows == 3 and o.schema_validity == pytest.approx(2 / 3)
    assert o.emotion.accuracy == pytest.approx(1 / 3) and o.action.accuracy == 1.0
    assert o.emotion.confusion["apologetic"] == {"firm": 1}
    assert o.policy_violation_rate == pytest.approx(1 / 3)
    assert o.policy_violations == {"forbidden phrase 'police'": 1}
    assert (o.already_paid_firm, o.n_already_paid) == (1, 1)
    assert (o.citations.precision, o.citations.recall) == (1.0, pytest.approx(1 / 3))
    assert o.language_match == pytest.approx(2 / 3)  # the English fallback misses
    assert (o.pure_english_to_mixed, o.n_mixed_callers) == (pytest.approx(1 / 3), 3)
    assert set(report.by_lang) == {"hi-en", "te-en"}
    assert report.by_lang["te-en"].schema_validity == 0.0
    assert set(report.by_situation) == {"already_paid", "wants_extension"}
    # Every call 'takes' 10 ms; the first one is cold and kept out of the warm stats.
    assert [r.cold for r in report.rows] == [True, False, False]
    assert report.cold_llm_ms == (pytest.approx(10.0),)
    assert o.llm_latency is not None and o.llm_latency.n == 2
    assert o.llm_latency.p50_ms == pytest.approx(10.0)
    assert report.examples[0].id == "d0#2"  # problems first


def test_limit_and_plain_llm(rows: list[SynthRow], prompt: ScenarioPrompt, retriever: Any) -> None:
    report = _run(StubLLM(StubLLMConfig()), rows, prompt, retriever=retriever, limit=2)
    assert report.overall.n_rows == 2 and report.overall.schema_validity == 1.0


def test_resumes_after_a_crash(
    tmp_path: Path,
    scripted: Any,
    outputs: list[ParseResult],
    rows: list[SynthRow],
    prompt: ScenarioPrompt,
    retriever: Any,
) -> None:
    log = DialogueProgressLog(tmp_path / "live" / "dialogue.jsonl")
    crashing = scripted([*outputs[:2], RuntimeError("GPU hiccup")])
    with pytest.raises(RuntimeError):
        _run(crashing, rows, prompt, retriever=retriever, progress=log)
    meta, done = log.read()
    assert meta is not None and meta.total == 3 and [r.id for r in done] == ["d0#2", "d1#2"]

    rest = scripted(outputs[2:])
    report = _run(rest, rows, prompt, retriever=retriever, progress=log, resume=True)
    assert len(rest.calls) == 1 and report.overall.n_rows == 3
    assert report.overall.schema_validity == pytest.approx(2 / 3)
    assert [r.cold for r in report.rows] == [True, False, True]  # one warm-up per process
    assert len(log.read()[1]) == 3

    with pytest.raises(ValueError, match="different run"):
        _run(scripted([]), rows[:1], prompt, retriever=retriever, progress=log, resume=True)


def test_duplicate_row_ids_are_refused(
    rows: list[SynthRow], prompt: ScenarioPrompt, retriever: Any
) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _run(StubLLM(StubLLMConfig()), [rows[0], rows[0]], prompt, retriever=retriever)
