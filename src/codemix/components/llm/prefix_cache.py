"""Prefilled KV of the static prompt prefix, shared by mlx-lm calls that open with it.

Prefill is split where a prompt stops sharing tokens with an anchor (the scenario's static
system message), so the split depends on the prompt alone, never on earlier calls. The first
chunk's KV is then a pure function of its tokens: it is computed once, kept, and copied into
every later call that starts with the same tokens.

The split is the same with reuse on or off: on Apple GPUs a token's KV bits depend on how
many rows its prefill pass had (MLX picks quantized-matmul kernels by row count), so only an
identical schedule gives identical greedy output.
"""

import copy
import importlib
import threading
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

MIN_PREFIX_TOKENS = 64  # a shorter shared prefix is not worth a prefill pass of its own
PREFILL_STEP = 2048  # mlx-lm's default prefill_step_size


def common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def split_point(prompt: Sequence[int], anchor: Sequence[int]) -> int:
    """Tokens to prefill as their own chunk; 0 = one pass. Leaves the last token to decode."""
    n = min(common_prefix_len(prompt, anchor), len(prompt) - 1)
    return n if n >= MIN_PREFIX_TOKENS else 0


class PrefixStore:
    """Up to `size` prefilled per-layer caches keyed by their token ids; LRU goes first.

    Entries are never written after `put`: callers generate on a copy.
    """

    def __init__(self, size: int = 4) -> None:
        self.size = size
        self._entries: OrderedDict[tuple[int, ...], list[Any]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, tokens: tuple[int, ...]) -> list[Any] | None:
        layers = self._entries.get(tokens)
        if layers is not None:
            self._entries.move_to_end(tokens)
        return layers

    def put(self, tokens: tuple[int, ...], layers: list[Any]) -> None:
        self._entries[tokens] = layers
        self._entries.move_to_end(tokens)
        while len(self._entries) > self.size:
            self._entries.popitem(last=False)


class PrefixKV:
    """Splits prompts at the anchor and supplies the first chunk's KV, reused or fresh."""

    def __init__(self, model: Any, anchor: Sequence[int], *, reuse: bool) -> None:
        self.model = model
        self.anchor = list(anchor)
        self.reuse = reuse
        self._store = PrefixStore()
        self._lock = threading.Lock()
        ops: Any = importlib.import_module("mlx_lm.models.cache")
        # Trimmable = plain per-token KV. Others (sliding window, recurrent state) get one pass.
        self.enabled = bool(ops.can_trim_prompt_cache(ops.make_prompt_cache(model)))

    def split(self, prompt: Sequence[int]) -> int:
        return split_point(prompt, self.anchor) if self.enabled else 0

    def take(self, prefix: tuple[int, ...]) -> tuple[list[Any], int]:
        """Per-layer caches holding `prefix` for one call, and how many tokens were reused."""
        if not self.reuse:
            return self._prefill(prefix), 0
        with self._lock:
            layers = self._store.get(prefix)
            reused = len(prefix) if layers is not None else 0
            if layers is None:
                layers = self._prefill(prefix)
                self._store.put(prefix, layers)
            return copy.deepcopy(layers), reused

    def _prefill(self, tokens: Sequence[int]) -> list[Any]:
        """Fresh caches holding the KV of `tokens`, computed as mlx-lm's prefill loop does."""
        mx: Any = importlib.import_module("mlx.core")
        ops: Any = importlib.import_module("mlx_lm.models.cache")
        layers: list[Any] = ops.make_prompt_cache(self.model)
        for i in range(0, len(tokens), PREFILL_STEP):
            self.model(mx.array([list(tokens[i : i + PREFILL_STEP])]), cache=layers)
            mx.eval([c.state for c in layers])
        return layers
