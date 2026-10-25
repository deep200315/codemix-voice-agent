from typing import Any

from codemix.components.llm.reply_parser import ParseResult
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.dialogue_eval import DialogueReport
from codemix.domain.synth import SynthRow
from codemix.evals.stage.dialogue import evaluate_dialogue
from codemix.evals.stage.dialogue_report import pick_examples, summary, to_markdown


def _report(
    scripted: Any,
    outputs: list[ParseResult],
    rows: list[SynthRow],
    prompt: ScenarioPrompt,
    retriever: Any,
) -> DialogueReport:
    return evaluate_dialogue(scripted(outputs), rows, prompt, retriever, k=2, config_name="t")


def test_markdown_and_summary(
    scripted: Any,
    outputs: list[ParseResult],
    rows: list[SynthRow],
    prompt: ScenarioPrompt,
    retriever: Any,
) -> None:
    report = _report(scripted, outputs, rows, prompt, retriever)
    md = to_markdown(report)
    assert "| all | 3 | 66.7% |" in md and "| te-en | 1 |" in md and "| already_paid |" in md
    assert "Emotion (rows = gold, columns = predicted)" in md
    assert "policy: forbidden phrase 'police'" in md and "schema FAIL" in md
    short = summary(report)
    assert short.rows == () and short.overall == report.overall
    assert DialogueReport.model_validate_json(report.model_dump_json()) == report


def test_pick_examples_puts_problems_first(
    scripted: Any,
    outputs: list[ParseResult],
    rows: list[SynthRow],
    prompt: ScenarioPrompt,
    retriever: Any,
) -> None:
    results = _report(scripted, outputs, rows, prompt, retriever).rows
    # d0 (threat) and d2 (schema failure) are problems; n=2 keeps one of them, then d1.
    assert [r.id for r in pick_examples(results, n=2)] == ["d0#2", "d1#2"]
    assert [r.id for r in pick_examples(results, n=6)] == ["d0#2", "d2#2", "d1#2"]
