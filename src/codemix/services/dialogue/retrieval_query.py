"""The one retrieval query used at inference, in SFT data prep and in the dialogue eval.

The caller's latest line alone is often just "haan" or "kitna?"; adding the agent turn it
answers gives the retriever the topic. Measured on 600 citing training rows with BGE-M3,
widening the query barely moves gold-chunk hits (47.7% -> 48.8% at k=4), while k matters
far more (70.8% at k=8). Training and inference must use the same query and k, or the
model learns to cite chunks it won't be shown.

At inference the caller's turn enters the query as heard (`heard=`), not romanized as the
history holds it: BGE-M3 finds the gold chunk for 90-95% of native-script queries as
written, against 50-85% after `romanize` (results/2026-11-03/rag_*_bge_m3_query_forms.md).
The retriever's `query_form` then decides what it embeds; a Latin turn is the same query
either way, and the training data (romanized) never has a native-script turn.
"""

from collections.abc import Sequence

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.text.romanize import has_native_script

RETRIEVAL_TURNS = 2
DEFAULT_K = 6


def retrieval_query(
    turns: Sequence[Turn], *, n_turns: int = RETRIEVAL_TURNS, heard: str | None = None
) -> str:
    """Text of the last `n_turns` turns (the caller's newest turn last).

    `heard` is the newest caller turn as heard (before `romanize`); it replaces that turn's
    history text. Ignored when the newest turn is not the caller's.
    """
    texts = [t.text for t in turns[-n_turns:]]
    if heard is not None and turns and turns[-1].speaker is Speaker.USER:
        texts[-1] = heard
    return " ".join(texts).strip()


def query_form_attrs(retriever: object, query: str) -> dict[str, str | bool]:
    """RAG span attributes: the retriever's `query_form` and whether the query had native
    script (without it, every form searches the same text). Retrievers without forms (stub,
    none) search the query as given: "as_heard"."""
    return {
        "query_form": str(getattr(retriever, "query_form", "as_heard")),
        "native_script": has_native_script(query),
    }
