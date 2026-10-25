import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Emotion, Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import TurnFeatures
from codemix.domain.routing_eval import RouterLabel
from codemix.domain.synth import SynthPersona, SynthRow

KB = [
    Chunk(
        id="extension_policy#0", text="EMI extension up to 14 days, once a year.", source="kb/e.md"
    ),
    Chunk(id="late_fees#1", text="Late fee is 2% after a 3 day grace period.", source="kb/l.md"),
    Chunk(id="already_paid#1", text="Payments take 2 working days to reflect.", source="kb/a.md"),
    Chunk(id="hardship_support#0", text="Hardship plans need income proof.", source="kb/h.md"),
]


class FakeRetriever:
    """Always ranks the KB in order; records the queries it was sent."""

    name = "fake:in-order"

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        self.queries.append((query, k))
        return [c.model_copy(update={"score": 1.0 - i / 10}) for i, c in enumerate(self.chunks[:k])]


@pytest.fixture
def kb() -> list[Chunk]:
    return KB


@pytest.fixture
def retriever() -> FakeRetriever:
    return FakeRetriever(KB)


@pytest.fixture
def prompt(repo_root: Path) -> ScenarioPrompt:
    return load_scenario_prompt("collections", repo_root / "scenarios")


MakeRow = Callable[..., SynthRow]


@pytest.fixture
def make_row() -> MakeRow:
    def make(
        template_id: str = "tpl-a",
        *,
        citations: tuple[str, ...] = ("extension_policy#0",),
        caller: str = "Salary late hai, EMI thoda aage kar sakte hain?",
        lang: Lang = Lang.HI_EN,
        turn: int = 0,
        **kw: Any,
    ) -> SynthRow:
        history = (
            Turn(speaker=Speaker.AGENT, text="Namaste, main Priya, Sahaj Finance se.", lang=lang),
            Turn(speaker=Speaker.USER, text=caller, lang=lang),
        )
        fields: dict[str, Any] = {
            "template_id": template_id,
            "dialogue_id": f"{template_id}-d{turn}",
            "scenario": "collections",
            "persona": SynthPersona(lang=lang, english_share=0.3, mood="calm", age_band="26-40"),
            "situation": "salary_delay",
            "history": history,
            "reply": AgentReply(
                text="Ji, 14 din ka extension mil sakta hai.",
                emotion=Emotion.EMPATHETIC,
                action=Action.SCHEDULE_CALLBACK,
                citations=citations,
            ),
        }
        return SynthRow(**(fields | kw))

    return make


def synthetic_labels(n: int = 200, seed: int = 0) -> list[RouterLabel]:
    """Disputes and long turns need the large model; everything else the small one handles."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        dispute = rng.random() < 0.3
        length = rng.randrange(3, 40)
        hard = dispute or length > 30
        small = rng.uniform(2.0, 3.0) if hard else rng.uniform(4.0, 5.0)
        large = small + (rng.uniform(1.0, 2.0) if hard else rng.uniform(-0.2, 0.2))
        features = TurnFeatures(
            intent="dispute" if dispute else rng.choice(["other", "extension_request"]),
            asr_confidence=rng.uniform(0.6, 1.0),
            retrieval_top_score=rng.uniform(0.3, 0.9),
            caller_sentiment=-0.3 if dispute else 0.0,
            turn_index=rng.randrange(8),
            dispute_flag=dispute,
            utterance_length=length,
        )
        rows.append(
            RouterLabel(
                id=f"t{i}",
                call_id=f"c{i // 4}",
                features=features,
                small_score=small,
                large_score=large,
            )
        )
    return rows


@pytest.fixture
def make_labels() -> Callable[..., list[RouterLabel]]:
    return synthetic_labels


@pytest.fixture
def tiny_train_cfg(tiny_whisper: Path, tmp_path: Path) -> Any:
    """`make(**overrides)`: an AsrTrainConfig for the tiny Whisper, on CPU, in tmp_path."""
    from codemix.training.asr_config import AsrTrainConfig

    def make(**kw: Any) -> AsrTrainConfig:
        fields: dict[str, Any] = {
            "base_model": str(tiny_whisper),
            "lora_r": 4,
            "lora_alpha": 8.0,
            "batch_size": 2,
            "grad_accum": 2,
            "max_steps": 4,
            "warmup_steps": 1,
            "learning_rate": 1e-2,
            "device": "cpu",
            "num_workers": 0,
            "valid_fraction": 0.25,
            "valid_max_rows": 2,
            "log_every": 1,
            "eval_every": 100,
            "save_every": 2,
            "output_dir": tmp_path / "run",
        }
        return AsrTrainConfig(**(fields | kw))

    return make
