import gc
import json
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.components.llm.chat_llm import ChatLLM
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Lang, Speaker
from codemix.domain.retrieval import Chunk
from codemix.services.dialogue.retrieval_query import retrieval_query
from codemix.services.dialogue.signals import detect_signals
from codemix.training.router_pair_row import CONTEXT_CHARS
from codemix.training.router_pairs import build_pairs
from codemix.training.router_progress import PairProgressLog

SMALL_OK = json.dumps(
    {
        "text": "Ji, 14 din ka extension mil sakta hai.",
        "emotion": "empathetic",
        "action": "continue",
        "citations": ["extension_policy#0"],
    }
)
LARGE_OK = json.dumps(
    {"text": "Ji bilkul, EMI ek baar 14 din aage ho sakti hai.", "action": "schedule_callback"}
)


@pytest.fixture
def llm(recording_chat: Any, chat_llm: Any) -> Callable[..., ChatLLM]:
    """A `ChatLLM` replaying `script`; `llm(...).prompt` is the collections prompt."""

    def make(*script: str | Exception, **kw: Any) -> ChatLLM:
        return chat_llm(recording_chat(*script, **kw))  # type: ignore[no-any-return]

    return make


def chat(model: ChatLLM) -> Any:
    return model._chat  # the RecordingChat behind it


def test_both_models_get_identical_messages_from_one_retrieval(
    make_row: Any, retriever: Any, prompt: ScenarioPrompt, llm: Any, kb: list[Chunk]
) -> None:
    rows = [make_row("a"), make_row("b", caller="Late fee kitna lagega?")]
    small, large = llm(SMALL_OK), llm("Sorry, I cannot help with that.")

    pairs = build_pairs(rows, small, large, retriever, prompt, k=2)

    assert len(chat(small).seen) == 2 and chat(small).seen == chat(large).seen
    assert retriever.queries == [(retrieval_query(r.history), 2) for r in rows]
    assert "extension_policy#0" in chat(small).seen[0][0].content  # the context is in the prompt
    p = pairs[0]
    assert (p.id, p.call_id, p.lang, p.situation) == ("a-d0#2", "a-d0", Lang.HI_EN, "salary_delay")
    assert p.history == rows[0].history
    assert p.context_ids == ("extension_policy#0", "late_fees#1")
    assert p.context_texts == (kb[0].text, kb[1].text)
    assert p.small.citations == ("extension_policy#0",) and p.small_schema_ok
    assert not p.large_schema_ok and p.large.text
    assert p.small_ms >= 0 and p.large_ms >= 0
    assert [q.id for q in pairs] == ["a-d0#2", "b-d0#2"]


def test_features_describe_the_last_caller_turn(
    make_row: Any, retriever: Any, prompt: ScenarioPrompt, llm: Any
) -> None:
    history = (
        Turn(speaker=Speaker.AGENT, text="Namaste, main Priya, Sahaj Finance se."),
        Turn(speaker=Speaker.USER, text="Maine loan nahi liya, bakwas band karo"),
        Turn(speaker=Speaker.AGENT, text="Ji, main abhi check karti hoon."),
        Turn(speaker=Speaker.USER, text="Pagal ho kya, baar baar call mat karo"),
    )
    row = make_row("x", history=history)

    [pair] = build_pairs([row], llm(SMALL_OK), llm(LARGE_OK), retriever, prompt, k=3)

    f = pair.features
    assert f.intent == str(detect_signals(history[-1].text).intent)
    assert f.asr_confidence == 1.0  # text mode
    assert f.retrieval_top_score == 1.0
    assert f.turn_index == 1 and f.utterance_length == 8
    assert f.dispute_flag  # raised on the earlier caller turn
    assert f.angry_streak == 2 and f.caller_sentiment < 0
    assert f.small_model_logprob is None


def test_long_chunks_are_shortened_for_the_judges(
    make_row: Any, retriever: Any, prompt: ScenarioPrompt, llm: Any
) -> None:
    long = type(retriever)([Chunk(id="long#0", text="word " * 400, score=0.5)])
    [pair] = build_pairs([make_row()], llm(SMALL_OK), llm(SMALL_OK), long, prompt, k=2)
    assert len(pair.context_texts[0]) <= CONTEXT_CHARS and pair.context_texts[0].endswith("…")


def test_resume_skips_replies_already_logged(
    tmp_path: Path, make_row: Any, retriever: Any, prompt: ScenarioPrompt, llm: Any
) -> None:
    rows = [make_row(t) for t in ("a", "b", "c")]
    log = PairProgressLog(tmp_path / "pairs.progress.jsonl")
    crashing = llm(LARGE_OK, RuntimeError("GPU hiccup"))
    with pytest.raises(RuntimeError):
        build_pairs(
            rows, llm(SMALL_OK), crashing, retriever, prompt, k=2, progress=log, sequential=True
        )
    meta, done = log.read()
    assert meta is not None and meta.total == 3
    assert [(r.side, r.id) for r in done] == [
        ("small", "a-d0#2"),
        ("small", "b-d0#2"),
        ("small", "c-d0#2"),
        ("large", "a-d0#2"),
    ]

    loaded: list[str] = []
    small, large = llm(SMALL_OK), llm(LARGE_OK)

    def loader(side: str, model: ChatLLM) -> Callable[[], ChatLLM]:
        def load() -> ChatLLM:
            loaded.append(side)
            return model

        return load

    n_queries = len(retriever.queries)
    pairs = build_pairs(
        rows,
        loader("small", small),
        loader("large", large),
        retriever,
        prompt,
        k=2,
        progress=log,
        resume=True,
        sequential=True,
    )

    assert loaded == ["large"] and chat(small).seen == []  # every small reply was logged
    assert len(chat(large).seen) == 2  # rows b and c
    assert len(retriever.queries) == n_queries  # the logged context is reused, not re-retrieved
    assert [p.id for p in pairs] == ["a-d0#2", "b-d0#2", "c-d0#2"]
    assert len(log.read()[1]) == 6

    with pytest.raises(ValueError, match="different run"):
        build_pairs(
            rows, small, large, retriever, prompt, k=2, progress=log, resume=True, small_name="x"
        )


@pytest.mark.parametrize("sequential", [True, False])
def test_sequential_holds_one_model_at_a_time(
    sequential: bool, make_row: Any, retriever: Any, prompt: ScenarioPrompt, llm: Any
) -> None:
    events: list[str] = []
    alive: dict[str, weakref.ref[ChatLLM]] = {}

    def loader(side: str) -> Callable[[], ChatLLM]:
        def load() -> ChatLLM:
            if sequential and side == "large":
                assert alive["small"]() is None, "the small model is still in memory"
            events.append(f"load:{side}")
            model: ChatLLM = llm(SMALL_OK, name=side, log=events)
            alive[side] = weakref.ref(model)
            return model

        return load

    def unload() -> None:
        gc.collect()
        events.append("unload")

    rows = [make_row("a"), make_row("b")]
    small, large = loader("small"), loader("large")
    build_pairs(rows, small, large, retriever, prompt, k=2, sequential=sequential, unload=unload)

    if sequential:
        smalls, larges = ["call:small"] * 2, ["call:large"] * 2
        assert events == ["load:small", *smalls, "unload", "load:large", *larges, "unload"]
    else:
        pairwise = ["call:small", "call:large"] * 2
        assert events == ["load:small", "load:large", *pairwise, "unload"]


def test_both_models_must_share_the_prompt(
    make_row: Any, retriever: Any, prompt: ScenarioPrompt, recording_chat: Any
) -> None:
    other = ScenarioPrompt(prompt.scenario, prompt.system_prompt + "\nAlways answer in English.")
    small = ChatLLM(recording_chat(SMALL_OK), prompt, max_tokens=64, temperature=0.0)
    large = ChatLLM(recording_chat(SMALL_OK), other, max_tokens=64, temperature=0.0)
    with pytest.raises(ValueError, match="different scenario prompt"):
        build_pairs([make_row()], small, large, retriever, prompt, k=2)


def test_duplicate_row_ids_are_rejected(
    make_row: Any, retriever: Any, prompt: ScenarioPrompt, llm: Any
) -> None:
    model = llm(SMALL_OK)
    with pytest.raises(ValueError, match="duplicate row ids"):
        build_pairs([make_row(), make_row()], model, model, retriever, prompt, k=2)
