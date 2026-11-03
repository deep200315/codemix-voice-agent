"""Generation with mlx-lm, reusing the prefilled KV of the scenario's static prompt prefix.

With an `anchor` (the static system message), prefill runs in two chunks: the tokens the
prompt shares with the anchor (`prefix_cache.split_point`), then the rest, which mlx-lm's
own `stream_generate` prefills before decoding. With `prefix_cache` on, the first chunk's
KV is kept and copied into later calls instead of being recomputed. The schedule is the
same either way, so greedy output with and without the cache is identical.

`MlxGeneration.finish_reason` is the last streamed response's: "stop" when the model emitted
EOS, "length" when it hit `max_tokens` (None from mlx-lm releases that do not report it).
"""

import contextlib
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from codemix.components.llm.prefix_cache import PrefixKV
from codemix.domain.llm import Completion, Message

Clock = Callable[[], float]


@dataclass(frozen=True)
class MlxGeneration:
    text: str
    token_ids: tuple[int, ...]
    prompt_tokens: int
    reused_tokens: int  # prompt tokens whose KV was copied from the prefix cache
    prefill_ms: float  # until the first generated token
    decode_ms: float
    finish_reason: str | None = None  # "stop" (EOS) or "length" (hit max_tokens)

    @property
    def total_ms(self) -> float:
        return self.prefill_ms + self.decode_ms


class MlxRunner:
    """A `ChatFn` over a loaded mlx-lm model; `complete` is its `CompletionFn`."""

    def __init__(
        self,
        mlx_lm: Any,
        model: Any,
        tokenizer: Any,
        *,
        prefix_cache: bool = True,
        anchor: Sequence[Message] = (),
        repetition_penalty: float = 1.0,
        repetition_context_size: int = 20,
        clock: Clock = time.perf_counter,
    ) -> None:
        self.mlx_lm = mlx_lm
        self.model = model
        self.tokenizer = tokenizer
        self.prefix_cache = prefix_cache
        self.anchor = tuple(anchor)
        self.repetition_penalty = repetition_penalty
        self.repetition_context_size = repetition_context_size
        self._clock = clock
        self._prefix: PrefixKV | None = None
        self._init_lock = threading.Lock()

    def __call__(self, messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
        return self.generate(messages, max_tokens, temperature).text

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float
    ) -> Completion:
        """The text plus why generation stopped (for the LLM span's `finish_reason`)."""
        out = self.generate(messages, max_tokens, temperature)
        return Completion(text=out.text, finish_reason=out.finish_reason)

    def with_prefix_cache(
        self, on: bool, *, anchor: Sequence[Message] | None = None
    ) -> "MlxRunner":
        """Another runner on the same loaded model, with its own empty cache."""
        return MlxRunner(
            self.mlx_lm,
            self.model,
            self.tokenizer,
            prefix_cache=on,
            anchor=self.anchor if anchor is None else anchor,
            repetition_penalty=self.repetition_penalty,
            repetition_context_size=self.repetition_context_size,
            clock=self._clock,
        )

    def tokenize(self, messages: Sequence[Message]) -> list[int]:
        """The ids `mlx_lm.generate` feeds for the chat-templated prompt text."""
        text = self.tokenizer.apply_chat_template(
            [m.as_dict() for m in messages], add_generation_prompt=True, tokenize=False
        )
        bos = getattr(self.tokenizer, "bos_token", None)
        special = bos is None or not text.startswith(bos)
        return list(self.tokenizer.encode(text, add_special_tokens=special))

    def generate(
        self, messages: Sequence[Message], max_tokens: int, temperature: float
    ) -> MlxGeneration:
        prompt = self.tokenize(messages)
        start = self._clock()
        prefix = self._prefix_kv()
        split = prefix.split(prompt) if prefix else 0
        layers, reused = prefix.take(tuple(prompt[:split])) if prefix and split else (None, 0)
        kwargs = _sampling_kwargs(
            temperature, self.repetition_penalty, self.repetition_context_size
        )
        if layers is not None:
            kwargs["prompt_cache"] = layers
        pieces: list[str] = []
        ids: list[int] = []
        first: float | None = None
        finish: str | None = None
        stream = self.mlx_lm.stream_generate(
            self.model, self.tokenizer, prompt=prompt[split:], max_tokens=max_tokens, **kwargs
        )
        with contextlib.closing(stream):
            for response in stream:
                first = self._clock() if first is None else first
                pieces.append(response.text)
                ids.append(int(response.token))
                finish = getattr(response, "finish_reason", None) or finish
        end = self._clock()
        first = end if first is None else first
        return MlxGeneration(
            text="".join(pieces),
            token_ids=tuple(ids),
            prompt_tokens=len(prompt),
            reused_tokens=reused,
            prefill_ms=1000 * (first - start),
            decode_ms=1000 * (end - first),
            finish_reason=finish,
        )

    def _prefix_kv(self) -> PrefixKV | None:
        if self.anchor and self._prefix is None:
            with self._init_lock:
                if self._prefix is None:
                    anchor = self.tokenize(self.anchor)
                    self._prefix = PrefixKV(self.model, anchor, reuse=self.prefix_cache)
        return self._prefix


def _sampling_kwargs(
    temperature: float, repetition_penalty: float, repetition_context_size: int
) -> dict[str, Any]:
    """mlx-lm >= 0.20 takes a `sampler`; older releases take `temp` directly.

    A repetition penalty above 1.0 is added as mlx-lm `logits_processors` where the release
    has them; on the old `temp` API it is ignored.
    """
    try:
        from mlx_lm.sample_utils import make_sampler
    except ImportError:
        return {"temp": temperature}
    kwargs: dict[str, Any] = {"sampler": make_sampler(temp=temperature)}
    if repetition_penalty > 1.0:
        try:
            from mlx_lm.sample_utils import make_logits_processors
        except ImportError:
            return kwargs
        kwargs["logits_processors"] = make_logits_processors(
            repetition_penalty=repetition_penalty, repetition_context_size=repetition_context_size
        )
    return kwargs
