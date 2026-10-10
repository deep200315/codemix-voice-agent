import pytest

from codemix.components.llm.json_extract import (
    balanced_objects,
    extract_json_candidates,
    loads_lenient,
    strip_markup,
)


def test_nested_objects_yield_only_the_outermost() -> None:
    assert balanced_objects('a {"b": {"c": 1}} d {"e": 2}') == ['{"b": {"c": 1}}', '{"e": 2}']


def test_unclosed_outer_brace_still_finds_inner_object() -> None:
    assert balanced_objects('note {see below {"text": "ok"}') == ['{"text": "ok"}']


def test_quotes_in_prose_do_not_confuse_balancing() -> None:
    assert balanced_objects('He said "hi. {"text": "a}b"}') == ['{"text": "a}b"}']


def test_deep_unbalanced_input_is_fast_and_empty() -> None:
    assert balanced_objects("{" * 100_000) == []


def test_candidates_are_fences_then_whole_then_last_to_first_deduped() -> None:
    raw = '{"a": 1} ```json\n{"f": 1}\n``` {"b": 2}'
    cands = extract_json_candidates(raw)
    assert cands[0] == '{"f": 1}'
    assert cands[1] == raw
    assert cands[2:] == ['{"b": 2}', '{"a": 1}']


def test_think_block_is_removed() -> None:
    assert extract_json_candidates("<think>{x}</think>{}") == ["{}"]


def test_unclosed_think_block_drops_everything() -> None:
    assert extract_json_candidates('<think>planning {"text": "x"}') == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ('{"a": 1,}', {"a": 1}),
        ("{'a': None, 'b': True}", {"a": None, "b": True}),
        ("[1, 2,]", [1, 2]),
    ],
)
def test_loads_lenient(raw: str, expected: object) -> None:
    assert loads_lenient(raw) == expected


@pytest.mark.parametrize("raw", ["{oops", "", "[" * 5000 + "]" * 5000, "__import__('os')"])
def test_loads_lenient_returns_none_on_failure(raw: str) -> None:
    assert loads_lenient(raw) is None


def test_strip_markup() -> None:
    raw = '## **Reply:** `Theek hai` {"broken": } ```json\n{oops\n```'
    assert strip_markup(raw) == "Reply: Theek hai"
