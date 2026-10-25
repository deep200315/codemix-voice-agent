from collections.abc import Callable, Sequence
from typing import Any

from codemix.components.llm.chat_llm import ChatLLM
from codemix.components.llm.reply_parser import parse_reply, parse_reply_with_status
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.llm import Message
from codemix.domain.retrieval import Chunk
from codemix.domain.synth import SynthRow
from codemix.training.sft_data import (
    assistant_json,
    build_sft_examples,
    gold_context_stats,
    last_caller_text,
)

MakeRow = Callable[..., SynthRow]


def _never(messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
    raise AssertionError("prompt building must not call the model")


def test_prompt_equals_chat_llm_messages(
    prompt: ScenarioPrompt, retriever: Any, kb: list[Chunk], make_row: MakeRow
) -> None:
    rows = [make_row(), make_row("tpl-b", citations=("hardship_support#0",))]
    examples = build_sft_examples(rows, prompt, retriever, kb=kb, k=2)
    llm = ChatLLM(_never, prompt, max_tokens=8, temperature=0.0)
    by_id = {c.id: c for c in kb}
    for row, ex in zip(rows, examples, strict=True):
        context = [by_id[i] for i in ex.context_ids]
        assert list(ex.messages[:-1]) == llm.messages(row.history, context)
        assert ex.messages[0].role == "system" and ex.messages[-1].role == "assistant"


def test_assistant_json_parses_back_to_the_gold_reply(
    prompt: ScenarioPrompt, retriever: Any, kb: list[Chunk], make_row: MakeRow
) -> None:
    row = make_row(citations=("late_fees#1", "extension_policy#0"))
    [ex] = build_sft_examples([row], prompt, retriever, kb=kb, k=4)
    raw = ex.messages[-1].content
    assert raw == assistant_json(row.reply) and ": " not in raw  # compact
    allowed = prompt.scenario.allowed_actions
    assert parse_reply(raw, allowed_actions=allowed) == row.reply
    assert parse_reply_with_status(raw, allowed_actions=allowed).ok


def test_retrieves_on_the_last_caller_turn(
    prompt: ScenarioPrompt, retriever: Any, kb: list[Chunk], make_row: MakeRow
) -> None:
    build_sft_examples([make_row(caller="Late fee kitna lagega?")], prompt, retriever, kb=kb, k=3)
    assert retriever.queries == [("Late fee kitna lagega?", 3)]


def test_missed_gold_chunk_is_appended_and_counted(
    prompt: ScenarioPrompt, retriever: Any, kb: list[Chunk], make_row: MakeRow
) -> None:
    rows = [
        make_row("t1", citations=("extension_policy#0",)),  # retrieved at rank 1
        make_row("t2", citations=("already_paid#1", "late_fees#1")),  # one missed
        make_row("t3", citations=()),
    ]
    examples = build_sft_examples(rows, prompt, retriever, kb=kb, k=2)
    assert examples[0].added_gold == ()
    assert examples[1].context_ids == ("extension_policy#0", "late_fees#1", "already_paid#1")
    assert examples[1].added_gold == ("already_paid#1",)
    assert "[already_paid#1]" in examples[1].messages[0].content
    stats = gold_context_stats(examples)
    assert (stats.rows, stats.rows_citing, stats.rows_gold_added, stats.chunks_added) == (
        3,
        2,
        1,
        1,
    )
    assert stats.gold_added_rate == 0.5


def test_citation_outside_the_kb_is_dropped_from_the_target(
    prompt: ScenarioPrompt, retriever: Any, kb: list[Chunk], make_row: MakeRow
) -> None:
    row = make_row(citations=("extension_policy#0", "made_up#9"))
    [ex] = build_sft_examples([row], prompt, retriever, kb=kb, k=2)
    assert ex.unknown_citations == ("made_up#9",)
    assert parse_reply(ex.messages[-1].content).citations == ("extension_policy#0",)
    assert gold_context_stats([ex]).unknown_citations == 1


def test_mlx_line_is_chat_format(
    prompt: ScenarioPrompt, retriever: Any, kb: list[Chunk], make_row: MakeRow
) -> None:
    import json

    [ex] = build_sft_examples([make_row()], prompt, retriever, kb=kb)
    line = json.loads(ex.mlx_line())
    assert list(line) == ["messages"]
    assert [m["role"] for m in line["messages"]] == ["system", "assistant", "user", "assistant"]
    assert all(set(m) == {"role", "content"} for m in line["messages"])


def test_last_caller_text() -> None:
    assert last_caller_text([]) == ""
    turns = [Turn(speaker=Speaker.USER, text="a"), Turn(speaker=Speaker.AGENT, text="b")]
    assert last_caller_text(turns) == "a"
