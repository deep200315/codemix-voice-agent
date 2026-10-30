import pytest

from codemix.components.tts.chunking import sentence_chunks, split_sentences, split_text


def test_splits_at_danda_period_question_and_exclamation() -> None:
    text = "नमस्ते जी। आपकी EMI कल due है. क्या आप pay कर पाएंगे? धन्यवाद!"
    assert split_sentences(text) == [
        "नमस्ते जी।",
        "आपकी EMI कल due है.",
        "क्या आप pay कर पाएंगे?",
        "धन्यवाद!",
    ]


def test_decimal_points_do_not_split() -> None:
    assert split_sentences("आपका due ₹2.5 हज़ार है. ठीक है?") == [
        "आपका due ₹2.5 हज़ार है.",
        "ठीक है?",
    ]


def test_short_sentences_are_packed_up_to_the_limit() -> None:
    text = "Ek. Do. Teen. Char."
    assert split_text(text, max_chars=10) == ["Ek. Do.", "Teen.", "Char."]
    assert split_text(text, max_chars=100) == ["Ek. Do. Teen. Char."]


def test_overlong_sentence_falls_back_to_word_boundaries() -> None:
    sentence = " ".join(["payment"] * 10) + "."
    chunks = split_text(sentence, max_chars=30)
    assert all(len(c) <= 30 for c in chunks)
    assert " ".join(chunks) == sentence


def test_blank_text_gives_no_chunks() -> None:
    assert split_text("   ", max_chars=50) == []
    assert sentence_chunks("   ", max_chars=50) == []


def test_sentence_chunks_never_pack_sentences_but_still_cap_them() -> None:
    assert sentence_chunks("Ek. Do. Teen. Char.", max_chars=100) == ["Ek.", "Do.", "Teen.", "Char."]
    long = " ".join(["payment"] * 10) + "."
    chunks = sentence_chunks(f"{long} Theek hai?", max_chars=30)
    assert chunks[-1] == "Theek hai?" and all(len(c) <= 30 for c in chunks)
    assert " ".join(chunks[:-1]) == long


def test_limit_must_be_positive() -> None:
    with pytest.raises(ValueError):
        split_text("hi", max_chars=0)
