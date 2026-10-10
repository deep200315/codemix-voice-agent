import pytest

from codemix.evals.metrics.wer import cer, error_counts, wer


def test_error_counts() -> None:
    c = error_counts(["a b c d"], ["a x c"])
    assert (c.hits, c.substitutions, c.deletions, c.insertions) == (2, 1, 1, 0)
    assert c.ref_words == 4
    assert c.rate == 0.5


def test_wer_is_corpus_level() -> None:
    # 1 error over 5 words in total, not the mean of per-utterance rates.
    assert wer(["a b c d", "e"], ["a b c d", "x"]) == pytest.approx(0.2)


def test_empty_hypothesis_is_all_deletions() -> None:
    assert wer(["a b"], [""]) == 1.0


def test_cer() -> None:
    assert cer(["kal"], ["kaal"]) == pytest.approx(1 / 3)


def test_length_mismatch() -> None:
    with pytest.raises(ValueError):
        wer(["a"], [])
