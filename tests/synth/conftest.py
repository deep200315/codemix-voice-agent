import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from codemix.config.loader import load_scenario
from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Emotion, Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.synth import SynthPersona, SynthRow

USER = "Madam meri salary abhi tak nahi aayi hai, main payment kaise karunga"
REPLY = "Main samajh sakti hoon, aap kab tak payment kar paayenge? Hum ek date fix kar lete hain"

GOOD_DIALOGUE: dict[str, Any] = {
    "turns": [
        {"speaker": "agent", "text": "Namaste, main Priya bol rahi hoon, aapka EMI due hai"},
        {"speaker": "user", "text": USER},
        {
            "speaker": "agent",
            "text": REPLY,
            "emotion": "empathetic",
            "action": "continue",
            "citations": ["policy#grace"],
        },
        {"speaker": "user", "text": "Theek hai, agle hafte salary aa jayegi toh kar dunga"},
        {
            "speaker": "agent",
            "text": "Bahut accha, main aapko agle hafte callback schedule kar deti hoon",
            "emotion": "cheerful",
            "action": "schedule_callback",
        },
    ]
}


@pytest.fixture
def scenario(repo_root: Path) -> ScenarioConfig:
    return load_scenario("collections", repo_root / "scenarios")


@pytest.fixture
def persona() -> SynthPersona:
    return SynthPersona(lang=Lang.HI_EN, english_share=0.3, mood="anxious", age_band="26-40")


MakeRow = Callable[..., SynthRow]


@pytest.fixture
def make_row(persona: SynthPersona) -> MakeRow:
    def make(
        reply: str = REPLY,
        user: str = USER,
        *,
        template_id: str = "tpl-a",
        action: Action = Action.CONTINUE,
        **kw: Any,
    ) -> SynthRow:
        fields: dict[str, Any] = {
            "template_id": template_id,
            "dialogue_id": f"{template_id}-0",
            "scenario": "collections",
            "persona": persona,
            "situation": "salary_delay",
            "history": (Turn(speaker=Speaker.USER, text=user),),
            "reply": AgentReply(text=reply, emotion=Emotion.EMPATHETIC, action=action),
        }
        return SynthRow(**(fields | kw))

    return make


class FakeTextGenerator:
    """Replays canned completions in order and records every prompt it was sent."""

    def __init__(self, outputs: list[str]) -> None:
        self._outputs: Iterator[str] = iter(outputs)
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, max_tokens: int, temperature: float) -> str:
        self.prompts.append(prompt)
        return next(self._outputs)


@pytest.fixture
def fake_generator() -> Callable[[list[str]], FakeTextGenerator]:
    return FakeTextGenerator


@pytest.fixture
def good_dialogue_json() -> str:
    return json.dumps(GOOD_DIALOGUE, ensure_ascii=False)
