from codemix.components.llm.prefix_cache import (
    MIN_PREFIX_TOKENS,
    PrefixStore,
    common_prefix_len,
    split_point,
)

ANCHOR = list(range(100))


def test_common_prefix_len() -> None:
    assert common_prefix_len([1, 2, 3], [1, 2, 4]) == 2
    assert common_prefix_len([1, 2], [1, 2, 3]) == 2
    assert common_prefix_len([], [1]) == 0
    assert common_prefix_len([5], [6]) == 0


def test_split_at_the_tokens_shared_with_the_anchor() -> None:
    assert split_point([*range(80), 7, 7, 7], ANCHOR) == 80
    assert split_point([*range(200)], ANCHOR) == 100


def test_split_leaves_the_last_token_to_decode() -> None:
    assert split_point(ANCHOR, ANCHOR) == 99
    assert split_point(ANCHOR[:70], ANCHOR) == 69


def test_short_shared_prefix_means_one_pass() -> None:
    short = [*range(MIN_PREFIX_TOKENS - 1), -1, -1]
    assert split_point(short, ANCHOR) == 0
    assert split_point([1, 2, 3], []) == 0


def test_store_evicts_least_recently_used() -> None:
    store = PrefixStore(size=2)
    store.put((1,), ["a"])
    store.put((2,), ["b"])
    assert store.get((1,)) == ["a"]  # (2,) is now the oldest
    store.put((3,), ["c"])
    assert store.get((2,)) is None and store.get((1,)) == ["a"] and len(store) == 2
