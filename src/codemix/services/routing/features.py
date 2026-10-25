"""Turn-router features from one caller turn (plan.md §6.2)."""

from collections.abc import Sequence

from codemix.domain.dialogue import SessionState
from codemix.domain.enums import Speaker
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import TurnFeatures
from codemix.domain.transcript import Transcript
from codemix.services.dialogue.signals import Intent, TurnSignals, detect_signals

# Intents that contest the debt itself; once raised, the whole call is a dispute call.
DISPUTE_INTENTS = frozenset({Intent.DISPUTE, Intent.ALREADY_PAID})


def extract_features(
    transcript: Transcript,
    signals: TurnSignals,
    state: SessionState,
    retrieved: Sequence[Chunk] = (),
) -> TurnFeatures:
    """Features for the turn being answered.

    `state` already includes this caller turn (as `TurnInput.state` does). `retrieved` may be
    empty when the router decides before retrieval; `small_model_logprob` stays None because
    no model has answered yet.
    """
    caller = [t.text for t in state.turns if t.speaker is Speaker.USER]
    earlier = caller[:-1] if caller and caller[-1] == transcript.text else caller
    scores = [c.score for c in retrieved if c.score is not None]
    disputed = signals.intent in DISPUTE_INTENTS or any(
        detect_signals(text).intent in DISPUTE_INTENTS for text in earlier
    )
    return TurnFeatures(
        intent=str(signals.intent),
        asr_confidence=transcript.confidence,
        retrieval_top_score=max(scores) if scores else None,
        caller_sentiment=signals.sentiment,
        turn_index=len(earlier),
        dispute_flag=disputed,
        utterance_length=len(transcript.text.split()),
        angry_streak=state.angry_streak,
    )
