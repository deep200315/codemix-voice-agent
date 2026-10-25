"""Dialogue LLM eval rows and reports on held-out synthetic templates (Task 11, plan.md §4)."""

from datetime import datetime

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.enums import Lang
from codemix.domain.latency_eval import LatencyStats
from codemix.domain.reply import AgentReply


class DialogueRowResult(DomainModel):
    """One scored turn; streamed to the progress log as soon as it is decoded."""

    id: str = Field(description="<dialogue_id>#<history length>")
    template_id: str
    dialogue_id: str
    lang: Lang
    situation: str
    caller_text: str
    gold: AgentReply
    pred: AgentReply
    schema_ok: bool
    parse_error: str | None = None
    context_ids: tuple[str, ...] = ()
    caller_indic_share: float | None = None
    reply_indic_share: float | None = None
    policy_violation: str | None = None
    already_paid: bool = Field(default=False, description="Caller says they already paid")
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    llm_ms: float = Field(default=0.0, ge=0.0)
    cold: bool = Field(default=False, description="First LLM call of its process (warm-up)")
    finished_at: datetime


class LabelMetrics(DomainModel):
    n: int = Field(ge=0)
    accuracy: float
    confusion: dict[str, dict[str, int]] = Field(description="gold label -> predicted -> count")


class CitationMetrics(DomainModel):
    precision: float = Field(description="Micro: correct citations / predicted citations")
    recall: float = Field(description="Micro: correct citations / gold citations")
    recall_in_context: float = Field(
        description="Recall over gold chunks the retriever actually showed the model"
    )


class DialogueMetrics(DomainModel):
    n_rows: int = Field(ge=0)
    schema_validity: float
    emotion: LabelMetrics
    action: LabelMetrics
    language_match: float = Field(description="|indic share reply - caller| <= tolerance")
    n_language_scored: int = Field(ge=0)
    pure_english_to_mixed: float = Field(
        description="Share of code-mixed callers that got a (near) pure-English reply"
    )
    n_mixed_callers: int = Field(ge=0)
    policy_violation_rate: float
    policy_violations: dict[str, int] = Field(default_factory=dict)
    citations: CitationMetrics
    mean_reply_words: float
    gold_mean_reply_words: float
    already_paid_firm: int = Field(ge=0, description="FIRM replies to already-paid callers")
    n_already_paid: int = Field(ge=0)
    llm_latency: LatencyStats | None = Field(default=None, description="Warm calls only")


class DialogueRunMeta(DomainModel):
    """Identifies a (resumable) eval run; written next to its progress log."""

    config_name: str
    model: str
    adapter: str | None = None
    rows_path: str
    retriever: str
    k: int = Field(ge=1)
    total: int = Field(ge=0)
    started_at: datetime

    def same_run(self, other: "DialogueRunMeta") -> bool:
        keys = ("config_name", "model", "adapter", "rows_path", "retriever", "k", "total")
        return all(getattr(self, k) == getattr(other, k) for k in keys)


class DialogueReport(DomainModel):
    config_name: str
    model: str
    adapter: str | None = None
    rows_path: str
    retriever: str
    k: int
    created_at: datetime
    cold_llm_ms: tuple[float, ...] = Field(default=(), description="First call of each process")
    overall: DialogueMetrics
    by_lang: dict[str, DialogueMetrics]
    by_situation: dict[str, DialogueMetrics]
    examples: tuple[DialogueRowResult, ...] = ()
    rows: tuple[DialogueRowResult, ...] = Field(
        default=(), description="Every scored row incl. latency; stripped from committed copies"
    )
