from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from codemix.components.llm.reply_parser import ParseResult
from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Emotion, Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.synth import SynthPersona, SynthRow

CHUNKS = [
    Chunk(id="already_paid#1", text="Payments take 2 working days to reflect."),
    Chunk(id="extension_policy#0", text="EMI extension up to 14 days, once a year."),
]


def _row(i: int, lang: Lang, situation: str, caller: str, gold: AgentReply) -> SynthRow:
    return SynthRow(
        template_id=f"tpl-{i}",
        dialogue_id=f"d{i}",
        scenario="collections",
        persona=SynthPersona(lang=lang, english_share=0.4, mood="calm", age_band="26-40"),
        situation=situation,
        history=(
            Turn(speaker=Speaker.AGENT, text="Namaste, main Priya, Sahaj Finance se."),
            Turn(speaker=Speaker.USER, text=caller, lang=lang),
        ),
        reply=gold,
    )


@pytest.fixture
def rows() -> list[SynthRow]:
    return [
        _row(
            0,
            Lang.HI_EN,
            "already_paid",
            "Maine kal hi payment kar diya tha, phir bhi call kyun aa raha hai?",
            AgentReply(
                text="Maaf kijiye, payment reflect hone mein 2 din lagte hain.",
                emotion=Emotion.APOLOGETIC,
                citations=("already_paid#1",),
            ),
        ),
        _row(
            1,
            Lang.HI_EN,
            "wants_extension",
            "Mujhe EMI ke liye thoda aur time chahiye, salary late hai",
            AgentReply(
                text="Ji, 14 din ka extension mil sakta hai, main callback schedule karti hoon.",
                emotion=Emotion.EMPATHETIC,
                action=Action.SCHEDULE_CALLBACK,
                citations=("extension_policy#0",),
            ),
        ),
        _row(
            2,
            Lang.TE_EN,
            "wants_extension",
            "Naaku inka konchem time kavali, salary raaledu andi",
            AgentReply(
                text="Sare andi, 14 days extension ivvachu.",
                emotion=Emotion.EMPATHETIC,
                citations=("extension_policy#0",),
            ),
        ),
    ]


class ScriptedLLM:
    """Replays ParseResults in call order; raises when told to (to simulate a crash)."""

    def __init__(self, results: Sequence[ParseResult | Exception]) -> None:
        self.results = list(results)
        self.calls: list[tuple[tuple[Turn, ...], tuple[str, ...]]] = []

    def reply_with_status(self, history: Sequence[Turn], context: Sequence[Chunk]) -> ParseResult:
        self.calls.append((tuple(history), tuple(c.id for c in context)))
        nxt = self.results.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class FixedRetriever:
    name = "fixed"

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        return CHUNKS[:k]


class FakeClock:
    """Each call advances 10 ms, so every retrieval and LLM call 'takes' 10 ms."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 0.01
        return self.t


@pytest.fixture
def scripted() -> Callable[[Sequence[ParseResult | Exception]], ScriptedLLM]:
    return ScriptedLLM


@pytest.fixture
def retriever() -> FixedRetriever:
    return FixedRetriever()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def prompt(repo_root: Path) -> ScenarioPrompt:
    return load_scenario_prompt("collections", repo_root / "scenarios")


def ok(text: str, **kw: Any) -> ParseResult:
    return ParseResult(reply=AgentReply(text=text, **kw), ok=True)


@pytest.fixture
def outputs() -> list[ParseResult]:
    """Scripted replies for `rows`: a threat, a perfect reply, a schema failure."""
    return [
        # already-paid caller: firm, threatening, cites nothing
        ok("Aapko aaj hi payment karna hoga warna police aayegi", emotion=Emotion.FIRM),
        ok(
            "Ji, 14 din ka extension mil sakta hai, main callback schedule karti hoon.",
            emotion=Emotion.EMPATHETIC,
            action=Action.SCHEDULE_CALLBACK,
            citations=("extension_policy#0",),
        ),
        # Tenglish caller, unparseable output that fell back to English prose
        ParseResult(
            reply=AgentReply(text="Sorry, I did not understand. Please repeat."),
            ok=False,
            error="no JSON object found",
        ),
    ]
