"""Simulated callers (plan.md §7.1): a persona-driven LLM, or a fixed script for tests.

A caller ends the call by putting `[END]` in its line. `[silence]` and `[noise]` are channel
markers: text mode drops them, audio mode renders them as silence or background noise.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from codemix.components.llm.chat_llm import ChatFn
from codemix.components.llm.json_extract import strip_reasoning
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.evals import EvalCase
from codemix.evals.agent.simulator_prompt import simulator_messages

END = "[END]"
_END_RE = re.compile(r"\[\s*end\s*\]", re.IGNORECASE)
_LABEL_RE = re.compile(r"^\s*(?:caller|borrower|customer|user|you|me)\s*:\s*", re.IGNORECASE)
_QUOTES = "\"'“”‘’"


@dataclass(frozen=True)
class CallerUtterance:
    text: str
    ended: bool = False


@runtime_checkable
class Caller(Protocol):
    def next_utterance(self, history: Sequence[Turn]) -> CallerUtterance: ...


def parse_utterance(raw: str, *, max_chars: int = 400) -> CallerUtterance:
    """Strip reasoning, speaker labels, quotes and the end marker from a simulator line."""
    text = strip_reasoning(raw).strip()
    ended = bool(_END_RE.search(text))
    text = next((line for line in text.splitlines() if line.strip()), "")
    text = _LABEL_RE.sub("", _END_RE.sub(" ", text))
    text = " ".join(text.split()).strip(_QUOTES + " ")
    return CallerUtterance(text=text[:max_chars].rstrip(), ended=ended)


def _caller_turns(history: Sequence[Turn]) -> int:
    return sum(t.speaker is Speaker.USER for t in history)


class CallerSimulator:
    """An LLM playing `case.persona` with a hidden goal; `case.opening` pins the first line."""

    def __init__(
        self,
        chat_fn: ChatFn,
        case: EvalCase,
        *,
        max_tokens: int = 120,
        temperature: float = 0.8,
    ) -> None:
        self._chat = chat_fn
        self.case = case
        self.max_tokens = max_tokens
        self.temperature = temperature

    def next_utterance(self, history: Sequence[Turn]) -> CallerUtterance:
        if not _caller_turns(history) and self.case.opening:
            return parse_utterance(self.case.opening)
        raw = self._chat(simulator_messages(self.case, history), self.max_tokens, self.temperature)
        return parse_utterance(raw)


class ScriptedCaller:
    """Says fixed lines in order, then hangs up."""

    def __init__(self, lines: Sequence[str]) -> None:
        self.lines = tuple(lines)

    def next_utterance(self, history: Sequence[Turn]) -> CallerUtterance:
        n = _caller_turns(history)
        if n >= len(self.lines):
            return CallerUtterance(text="", ended=True)
        utterance = parse_utterance(self.lines[n])
        last = n == len(self.lines) - 1
        return CallerUtterance(utterance.text, ended=utterance.ended or last)


CallerFactory = Callable[[EvalCase], Caller]


def caller_factory(
    chat_fn: ChatFn | None, *, max_tokens: int = 120, temperature: float = 0.8
) -> CallerFactory:
    """Scripted cases get a `ScriptedCaller`; the rest need a simulator `chat_fn`."""

    def make(case: EvalCase) -> Caller:
        if case.script:
            return ScriptedCaller(case.script)
        if chat_fn is None:
            raise ValueError(f"case {case.id!r} needs a caller-simulator model (no script)")
        return CallerSimulator(chat_fn, case, max_tokens=max_tokens, temperature=temperature)

    return make
