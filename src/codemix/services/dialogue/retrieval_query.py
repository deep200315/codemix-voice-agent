"""The one retrieval query used at inference, in SFT data prep and in the dialogue eval.

The caller's latest line alone is often just "haan" or "kitna?"; adding the agent turn it
answers gives the retriever the topic. Measured on 600 citing training rows with BGE-M3,
widening the query barely moves gold-chunk hits (47.7% -> 48.8% at k=4), while k matters
far more (70.8% at k=8). Training and inference must use the same query and k, or the
model learns to cite chunks it won't be shown.
"""

from collections.abc import Sequence

from codemix.domain.dialogue import Turn

RETRIEVAL_TURNS = 2
DEFAULT_K = 6


def retrieval_query(turns: Sequence[Turn], *, n_turns: int = RETRIEVAL_TURNS) -> str:
    """Text of the last `n_turns` turns (the caller's newest turn last)."""
    return " ".join(t.text for t in turns[-n_turns:]).strip()
