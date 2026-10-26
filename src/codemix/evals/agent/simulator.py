"""Simulated callers (plan.md §7.1): a persona-driven LLM, or a fixed script for tests.

A caller ends the call by putting `[END]` in its line. `[silence]` and `[noise]` are channel
markers: text mode drops them, audio mode renders them as silence or background noise; any
other bracketed text is a stage direction and is dropped.

The simulator's first line is a scripted pickup (or the case's `opening`). A later line that
breaks the role play (the lender's voice, a name placeholder, a script no persona speaks) is
resampled with a reminder, up to `role_retries` times. Its `[END]` is ignored on a question and
on its first two lines: Qwen2.5-7B hung up on 22 of 61 golden calls right after the agent's
introduction, 15 of 34 hang-ups on a question.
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
from codemix.domain.llm import Message
from codemix.evals.agent.simulator_prompt import PICKUP, ROLE_REMINDER, simulator_messages

END = "[END]"
_END_RE = re.compile(r"\[\s*end\s*\]", re.IGNORECASE)
_LABEL_RE = re.compile(r"^\s*(?:caller|borrower|customer|user|you|me)\s*:\s*", re.IGNORECASE)
_STAGE_RE = re.compile(r"\[(?!\s*(?:silence|noise|end)\s*\])[^\]]*\]", re.IGNORECASE)
_QUOTES = "\"'“”‘’"

# Only the lender's agent says these; the simulator has slipped into the other role.
_AGENT_VOICE = re.compile(
    "|".join(
        (
            r"\b(?:this is|i am|i'm|main|mai|nenu)\s+priya\b",
            r"\bpriya\s+(?:here|speaking|bol rahi|matladutunna)\b",
            r"\bthis is sahaj\b",
            r"\b(?:i am|i'm|we are|we're)\s+calling\s+from\s+sahaj\b",
            r"\bremind(?:ing)?\s+you\s+(?:about|of)\s+your\b",
            r"\ba\s+(?:quick\s+)?reminder\s+(?:about|that)\s+your\b",
            r"\byour\s+(?:next\s+)?(?:emi|loan repayment|repayment)\b[^.?!]{0,40}\bis\s+due\b",
            r"\bhow\s+(?:can|may)\s+i\s+(?:help|assist)\s+you\b",
            r"\bmay\s+i\s+know\s+your\s+name\b",
        )
    ),
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"\[\s*(?:your|my|caller'?s?|customer'?s?)\s+name\s*\]", re.IGNORECASE)
MIN_END_TURN = 3  # the first caller line that may end the call (1 = the pickup)
_FOREIGN = re.compile(r"[\u0600-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def role_break(raw: str) -> str | None:
    """Why a raw simulator line breaks the role play, or None when it is usable."""
    if _AGENT_VOICE.search(raw):
        return "speaks as the agent"
    if _PLACEHOLDER.search(raw):
        return "name placeholder"
    if _FOREIGN.search(raw):
        return "a script no persona speaks"
    return None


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
    text = _LABEL_RE.sub("", _STAGE_RE.sub(" ", _END_RE.sub(" ", text)))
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
        role_retries: int = 2,
    ) -> None:
        self._chat = chat_fn
        self.case = case
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.role_retries = role_retries
        self.role_breaks = 0  # lines resampled because they broke the role play

    def next_utterance(self, history: Sequence[Turn]) -> CallerUtterance:
        if not _caller_turns(history):
            if self.case.opening:
                return parse_utterance(self.case.opening)
            return CallerUtterance(text=PICKUP[self.case.persona.mix_at(1)])
        plain = simulator_messages(self.case, history)
        reminded = [Message(role="system", content=f"{plain[0].content}\n\n{ROLE_REMINDER}")]
        reminded += plain[1:]
        raw = ""
        for attempt in range(1 + self.role_retries):
            raw = self._chat(plain if attempt == 0 else reminded, self.max_tokens, self.temperature)
            if role_break(raw) is None:
                break
            self.role_breaks += 1
        said = parse_utterance(raw)  # the last try, even if it still breaks the role
        early = _caller_turns(history) + 1 < MIN_END_TURN
        if said.ended and said.text and (early or said.text.endswith("?")):
            return CallerUtterance(text=said.text, ended=False)
        return said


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
