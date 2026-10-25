"""Hand-written difficulty rules: the `rules` router kind's SMALL vs LARGE choice.

These are the "rules-only" point on the quality-vs-cost frontier (plan.md §6.2). A turn is
hard when the small model is most likely to get it wrong: disputes, upset callers, a weak
knowledge-base match, a transcript the ASR was only just sure of, or a long rambling turn.
"""

from codemix.domain.routing import TurnFeatures

BORDERLINE_ASR_MARGIN = 0.15  # tau <= confidence < tau + margin counts as borderline
NEGATIVE_SENTIMENT = -0.5
WEAK_RETRIEVAL = 0.3  # cosine score of the best chunk
LONG_UTTERANCE = 25  # words


def hard_turn_reason(features: TurnFeatures, *, tau: float) -> str | None:
    """Why this turn should go to the large model, or None if it looks easy."""
    f = features
    if f.dispute_flag:
        return "dispute"
    if f.caller_sentiment <= NEGATIVE_SENTIMENT:
        return f"negative_sentiment {f.caller_sentiment:.2f}"
    if f.asr_confidence < tau + BORDERLINE_ASR_MARGIN:
        return f"borderline_asr {f.asr_confidence:.2f}"
    if f.retrieval_top_score is not None and f.retrieval_top_score < WEAK_RETRIEVAL:
        return f"weak_retrieval {f.retrieval_top_score:.2f}"
    if f.utterance_length >= LONG_UTTERANCE:
        return f"long_utterance {f.utterance_length}"
    return None
