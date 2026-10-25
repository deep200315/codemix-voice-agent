"""Groundedness: the share of agent factual claims that cite retrieved KB chunks (§7.3).

Deliberately simple and testable: a claim is an agent turn with a digit or a policy keyword;
it is supported when the reply carries citations (the LLM wrapper keeps only citations of
chunks that were actually retrieved).
"""

from codemix.domain.agent_eval import Conversation, ScoreResult
from codemix.domain.evals import EvalCase
from codemix.evals.agent.scorers.text_match import mentions_any

POLICY_KEYWORDS: tuple[str, ...] = (
    "late fee",
    "late payment charge",
    "penal charge",
    "penalty",
    "jurmana",
    "grace period",
    "extension",
    "foreclosure",
    "interest",
    "byaaj",
    "bounce charge",
    "waive",
    "waiver",
    "noc",
    "restructuring",
    "hardship",
    "working days",
    "refund",
    "credit score",
    "cibil",
)


def is_claim(text: str, keywords: tuple[str, ...] = POLICY_KEYWORDS) -> bool:
    return any(ch.isdigit() for ch in text) or mentions_any([text], keywords)


def score_groundedness(
    case: EvalCase,
    conversation: Conversation,
    *,
    keywords: tuple[str, ...] = POLICY_KEYWORDS,
) -> ScoreResult:
    claims = [ex for ex in conversation.exchanges if is_claim(ex.reply.text, keywords)]
    unsupported = [ex.index for ex in claims if not ex.reply.citations]
    supported = len(claims) - len(unsupported)
    return ScoreResult(
        name="groundedness",
        passed=not unsupported,
        score=supported / len(claims) if claims else None,
        metrics={"claims": float(len(claims)), "supported": float(supported)},
        failures=tuple(f"turn {i}: factual claim without a citation" for i in unsupported),
    )
