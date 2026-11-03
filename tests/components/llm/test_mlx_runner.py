import sys
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from codemix.components.llm.mlx import prefix_anchor
from codemix.components.llm.mlx_runner import MlxRunner
from codemix.components.llm.prefix_cache import split_point
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Lang, Speaker
from codemix.domain.llm import Message
from codemix.domain.retrieval import Chunk

MakeRunner = Callable[..., MlxRunner]


@pytest.fixture
def anchor(prompt: ScenarioPrompt) -> list[Message]:
    return prefix_anchor(prompt)


@pytest.fixture
def make_runner(
    fake_mlx_lm: Any,
    fake_model: Any,
    fake_tokenizer: Any,
    fake_cache_ops: Any,
    anchor: list[Message],
) -> MakeRunner:
    def make(**kw: Any) -> MlxRunner:
        return MlxRunner(fake_mlx_lm, fake_model, fake_tokenizer, **{"anchor": anchor, **kw})

    return make


@pytest.fixture
def turns(prompt: ScenarioPrompt, history: list[Turn]) -> list[list[Message]]:
    """Three turns of one call: new chunks each time; the third caller switches to Tenglish."""
    fee = Chunk(id="late_fees#0", text="A late fee applies after the grace period.")
    ext = Chunk(id="p1", text="Extensions up to 14 days, once per loan.")
    more = [*history, Turn(speaker=Speaker.USER, text="Late fee kitna lagega?")]
    te = [*more, Turn(speaker=Speaker.USER, text="Nenu pay chesanu andi", lang=Lang.TE_EN)]
    return [prompt.messages(history, [ext]), prompt.messages(more, [fee]), prompt.messages(te, [])]


def test_without_an_anchor_prefill_is_one_pass(
    make_runner: MakeRunner, fake_mlx_lm: Any, fake_model: Any, turns: list[list[Message]]
) -> None:
    runner = make_runner(anchor=())
    out = runner.generate(turns[0], 96, 0.3)
    [call] = fake_mlx_lm.calls
    assert call["prompt"] == runner.tokenize(turns[0]) and "prompt_cache" not in call
    assert fake_model.passes == [] and call["temp"] == 0.3 and call["max_tokens"] == 96
    assert out.text == fake_mlx_lm.reply and out.reused_tokens == 0
    assert out.prompt_tokens == len(call["prompt"])
    assert runner(turns[0], 96, 0.3) == fake_mlx_lm.reply  # also a ChatFn


@pytest.mark.parametrize("prefix_cache", [False, True])
def test_prefill_is_split_at_the_static_prefix(
    make_runner: MakeRunner,
    fake_mlx_lm: Any,
    fake_model: Any,
    anchor: list[Message],
    turns: list[list[Message]],
    prefix_cache: bool,
) -> None:
    runner = make_runner(prefix_cache=prefix_cache)
    ids = [runner.tokenize(m) for m in turns[:2]]
    split = split_point(ids[0], runner.tokenize(anchor))
    assert split == split_point(ids[1], runner.tokenize(anchor)) > 1000
    outs = [runner.generate(m, 96, 0.0) for m in turns[:2]]
    # Identical schedule either way: the cache only skips recomputing the first chunk.
    assert [(c["prompt"], c["cached"]) for c in fake_mlx_lm.calls] == [
        (p[split:], split) for p in ids
    ]
    assert fake_model.passes == [ids[0][:split]] * (1 if prefix_cache else 2)
    assert [o.reused_tokens for o in outs] == [0, split if prefix_cache else 0]
    assert outs[0].token_ids == outs[1].token_ids == tuple(ord(c) for c in fake_mlx_lm.reply)


def test_split_depends_on_the_prompt_not_on_earlier_calls(
    make_runner: MakeRunner, fake_mlx_lm: Any, turns: list[list[Message]]
) -> None:
    runner = make_runner()
    hi, te, hi_again = (runner.generate(m, 8, 0.0) for m in (turns[0], turns[2], turns[1]))
    split = [c["cached"] for c in fake_mlx_lm.calls]
    assert split[0] == split[2] > split[1] > 0  # the Language section differs for Tenglish
    assert (hi.reused_tokens, te.reused_tokens, hi_again.reused_tokens) == (0, 0, split[0])


def test_generation_never_writes_the_kept_prefix(
    make_runner: MakeRunner, fake_mlx_lm: Any, turns: list[list[Message]]
) -> None:
    runner = make_runner()
    runner.generate(turns[0], 96, 0.0)
    fake_mlx_lm.fail = True
    with pytest.raises(RuntimeError):
        runner.generate(turns[1], 96, 0.0)
    fake_mlx_lm.fail = False
    again = runner.generate(turns[1], 96, 0.0)
    assert again.reused_tokens == fake_mlx_lm.calls[-1]["cached"] == fake_mlx_lm.calls[0]["cached"]


def test_untrimmable_cache_falls_back_to_one_pass(
    make_runner: MakeRunner, fake_mlx_lm: Any, fake_cache_ops: Any, turns: list[list[Message]]
) -> None:
    fake_cache_ops.trimmable = False
    for prefix_cache in (True, False):
        out = make_runner(prefix_cache=prefix_cache).generate(turns[0], 96, 0.0)
        assert out.text == fake_mlx_lm.reply and out.reused_tokens == 0
    assert all("prompt_cache" not in c for c in fake_mlx_lm.calls)


def test_timings_split_at_the_first_token(
    make_runner: MakeRunner, turns: list[list[Message]]
) -> None:
    ticks = iter([10.0, 10.5, 12.0])
    out = make_runner(anchor=(), clock=lambda: next(ticks)).generate(turns[0], 96, 0.0)
    assert (out.prefill_ms, out.decode_ms, out.total_ms) == (500.0, 1500.0, 2000.0)


def test_tokenize_follows_mlx_lm_bos_rule(fake_tokenizer: Any) -> None:
    seen: list[bool] = []
    tok = SimpleNamespace(
        bos_token="<",
        apply_chat_template=fake_tokenizer.apply_chat_template,
        encode=lambda text, add_special_tokens: seen.append(add_special_tokens) or [1],
    )
    MlxRunner(object(), object(), tok).tokenize([Message(role="user", content="hi")])
    assert seen == [False]  # the template already starts with the BOS text


def test_concurrent_calls_prefill_the_prefix_once(
    make_runner: MakeRunner, fake_model: Any, turns: list[list[Message]]
) -> None:
    runner = make_runner()
    threads = [
        threading.Thread(target=runner.generate, args=(turns[i % 2], 8, 0.0)) for i in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(fake_model.passes) == 1


def test_with_prefix_cache_shares_model_and_anchor(
    fake_tokenizer: Any, anchor: list[Message]
) -> None:
    model = object()
    runner = MlxRunner(object(), model, fake_tokenizer, anchor=anchor)
    off = runner.with_prefix_cache(False)
    assert off.model is model and off.tokenizer is fake_tokenizer and not off.prefix_cache
    assert off.anchor == runner.anchor and runner.with_prefix_cache(True, anchor=()).anchor == ()


def test_no_logits_processors_unless_a_repetition_penalty_is_set(
    make_runner: MakeRunner, fake_mlx_lm: Any, fake_sample_utils: Any, turns: list[list[Message]]
) -> None:
    make_runner().generate(turns[0], 96, 0.3)
    make_runner(repetition_penalty=1.15, repetition_context_size=32).generate(turns[0], 96, 0.3)
    default, penalised = fake_mlx_lm.calls
    assert default["sampler"] == penalised["sampler"] == ("sampler", 0.3)
    assert "logits_processors" not in default
    assert penalised["logits_processors"] == [("repetition_penalty", 1.15, 32)]


def test_penalty_is_ignored_where_mlx_lm_cannot_apply_it(
    make_runner: MakeRunner,
    fake_mlx_lm: Any,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[list[Message]],
) -> None:
    runner = make_runner(anchor=(), repetition_penalty=1.2)
    runner.generate(turns[0], 96, 0.3)  # fake_cache_ops hides sample_utils: the old `temp` API
    sampler_only = SimpleNamespace(make_sampler=lambda temp: ("sampler", temp))
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", sampler_only)
    runner.generate(turns[0], 96, 0.3)
    old, no_processors = fake_mlx_lm.calls
    assert old["temp"] == 0.3 and no_processors["sampler"] == ("sampler", 0.3)
    assert "logits_processors" not in old and "logits_processors" not in no_processors


def test_with_prefix_cache_keeps_the_repetition_penalty(
    make_runner: MakeRunner, fake_mlx_lm: Any, fake_sample_utils: Any, turns: list[list[Message]]
) -> None:
    runner = make_runner(repetition_penalty=1.1, repetition_context_size=32)
    for other in (runner.with_prefix_cache(False), runner.with_prefix_cache(True, anchor=())):
        assert (other.repetition_penalty, other.repetition_context_size) == (1.1, 32)
        other.generate(turns[0], 96, 0.0)
    processors = [c["logits_processors"] for c in fake_mlx_lm.calls]
    assert processors == [[("repetition_penalty", 1.1, 32)]] * 2


def test_finish_reason_says_whether_the_reply_was_cut_off(
    make_runner: MakeRunner, fake_mlx_lm: Any, turns: list[list[Message]]
) -> None:
    runner = make_runner()
    whole = runner.generate(turns[0], 4096, 0.0)
    assert whole.text == fake_mlx_lm.reply and whole.finish_reason == "stop"
    cut = runner.generate(turns[0], 8, 0.0)
    assert cut.text == fake_mlx_lm.reply[:8] and cut.finish_reason == "length"
    done = runner.complete(turns[0], 8, 0.0)  # the CompletionFn MlxLLM uses
    assert (done.text, done.finish_reason) == (cut.text, "length")


def test_finish_reason_is_none_when_mlx_lm_does_not_report_it(
    make_runner: MakeRunner, fake_mlx_lm: Any, turns: list[list[Message]]
) -> None:
    stream = fake_mlx_lm.stream_generate

    def old_stream(*args: Any, **kw: Any) -> Any:  # releases before `finish_reason` existed
        for r in stream(*args, **kw):
            yield SimpleNamespace(text=r.text, token=r.token)

    fake_mlx_lm.stream_generate = old_stream
    out = make_runner().generate(turns[0], 96, 0.0)
    assert out.text == fake_mlx_lm.reply and out.finish_reason is None
