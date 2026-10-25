"""Supervised fine-tuning examples for the dialogue LLM and their dataset manifest (Task 11)."""

import json
from datetime import datetime
from typing import Literal

from pydantic import Field, computed_field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Lang
from codemix.domain.llm import Message

SftSplit = Literal["train", "valid", "test"]
SFT_SPLITS: tuple[SftSplit, ...] = ("train", "valid", "test")


class SftExample(DomainModel):
    """One chat example: the exact inference prompt plus the gold reply as the last message."""

    template_id: str
    dialogue_id: str
    lang: Lang
    situation: str
    messages: tuple[Message, ...] = Field(min_length=2)
    context_ids: tuple[str, ...] = Field(description="Chunks shown in the prompt, in order")
    gold_citations: tuple[str, ...] = Field(default=(), description="As in the source row")
    added_gold: tuple[str, ...] = Field(
        default=(), description="Gold-cited chunks the retriever missed, appended to the context"
    )
    unknown_citations: tuple[str, ...] = Field(
        default=(), description="Gold citations not in the KB, dropped from the target"
    )

    def mlx_line(self) -> str:
        """One line of mlx-lm's chat format: {"messages": [{"role", "content"}, ...]}."""
        return json.dumps({"messages": [m.as_dict() for m in self.messages]}, ensure_ascii=False)


class SftSource(DomainModel):
    """Where the examples came from: enough to rebuild them or spot a stale prompt/index."""

    scenario: str
    retriever: str
    embedder: str
    index_dir: str = ""
    k: int = Field(ge=1)
    prompt_sha256: str = Field(description="sha256 of the system prompt + scenario config")
    files: dict[str, str] = Field(default_factory=dict, description="input file -> sha256")


class SftSplitStats(DomainModel):
    rows: int = Field(ge=0)
    templates: int = Field(ge=0)
    dialogues: int = Field(ge=0)
    max_chars: int = Field(ge=0)
    mean_chars: float = Field(ge=0.0)
    max_tokens: int = Field(ge=0, description="Longest example, per the manifest's token_counter")
    mean_tokens: float = Field(ge=0.0)
    sha256: str = ""


class GoldContextStats(DomainModel):
    """How often the retriever missed a chunk the gold reply cites."""

    rows: int = Field(ge=0)
    rows_citing: int = Field(ge=0, description="Rows whose gold reply cites at least one chunk")
    rows_gold_added: int = Field(ge=0, description="Rows that needed a gold chunk appended")
    chunks_added: int = Field(ge=0)
    unknown_citations: int = Field(ge=0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def gold_added_rate(self) -> float:
        """Share of citing rows whose context needed a gold chunk added."""
        return self.rows_gold_added / self.rows_citing if self.rows_citing else 0.0


class SftManifest(DomainModel):
    """Written next to {train,valid,test}.jsonl so every adapter traces back to its data."""

    created_at: datetime
    source: SftSource
    valid_frac: float
    seed: int
    token_counter: str
    splits: dict[SftSplit, SftSplitStats]
    gold_context: dict[SftSplit, GoldContextStats]
    shared_templates: int = Field(description="Templates in more than one split; must be 0")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def max_tokens(self) -> int:
        return max((s.max_tokens for s in self.splits.values()), default=0)
