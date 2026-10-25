"""Offline router labelling: answer an eval turn with both models and judge both (plan.md §6.2).

The rows this writes are what `router_train.py` trains on and `evals/stage/routing.py`
scores the routers against.
"""

from collections.abc import Sequence

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import TurnFeatures
from codemix.domain.routing_eval import RouterLabel
from codemix.interfaces.judge import Judge
from codemix.interfaces.llm import LLM

RUBRIC = (
    "Score 1-5 how well the final AGENT turn handles the caller: it follows the policy context, "
    "is polite and never threatening, replies in the caller's language mix, and moves the call "
    "toward a resolution. 5 = all of these; 1 = wrong, rude or off-policy."
)


def _judged(judge: Judge, history: Sequence[Turn], reply: AgentReply) -> float:
    turn = Turn(speaker=Speaker.AGENT, text=reply.text, emotion=reply.emotion, action=reply.action)
    return judge.score(RUBRIC, [*history, turn]).score


def label_turn(
    features: TurnFeatures,
    history: Sequence[Turn],
    chunks: Sequence[Chunk],
    *,
    small: LLM,
    large: LLM,
    judge: Judge,
    id: str = "",
    call_id: str = "",
) -> RouterLabel:
    """Both models answer the same turn with the same context; the judge scores each reply."""
    return RouterLabel(
        id=id,
        call_id=call_id,
        features=features,
        small_score=_judged(judge, history, small.reply(history, chunks)),
        large_score=_judged(judge, history, large.reply(history, chunks)),
    )
