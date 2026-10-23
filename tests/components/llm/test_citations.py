from codemix.components.llm.citations import normalize_citations
from codemix.domain.retrieval import Chunk

CTX = [
    Chunk(id="late_fees#1", text="a"),
    Chunk(id="late_fees#2", text="b"),
    Chunk(id="extension_policy#0", text="c"),
]


def test_exact_ids_kept_in_order_without_duplicates() -> None:
    assert normalize_citations(["late_fees#2", "late_fees#1", "late_fees#2"], CTX) == (
        "late_fees#2",
        "late_fees#1",
    )


def test_copied_headers_map_back_to_ids() -> None:
    raw = ["late_fees#2 (kb/late_fees.md) Late payment charges > Grace period"]
    assert normalize_citations(raw, CTX) == ("late_fees#2",)


def test_prefix_does_not_match_a_longer_id() -> None:
    assert normalize_citations(["late_fees#1"], [Chunk(id="late_fees#10", text="x")]) == ()


def test_unknown_or_unretrieved_ids_are_dropped() -> None:
    assert normalize_citations(["privacy_security#0", "made-up"], CTX) == ()
