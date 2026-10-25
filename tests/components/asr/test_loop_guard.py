import pytest

from codemix.components.asr.loop_guard import cap_words, collapse_repeats, guard_loops

# Shaped like the baseline's looping clips (results/2026-10-10): a real start, then one word
# or phrase repeated until Whisper's token limit cuts it off mid-phrase.
LOOPS = [
    (
        "अगर आप नया फोल्डर बनाना चाहते हैं तो " + "अगर " * 40,
        "अगर आप नया फोल्डर बनाना चाहते हैं तो अगर",
    ),
    (
        "इस tutorial में हम सीखेंगे " * 9 + "इस tutorial में",
        "इस tutorial में हम सीखेंगे",
    ),
    ("File menu पर click करें " + "click करें " * 12, "File menu पर click करें"),
    ("हाँ, हाँ, हाँ, हाँ, हाँ। तो चलिए", "हाँ, तो चलिए"),
    ("ok ok OK Ok ok", "ok"),
    ("a b a b a b a b c", "a b c"),
]


@pytest.mark.parametrize(("looped", "expected"), LOOPS)
def test_collapses_runaway_repetition(looped: str, expected: str) -> None:
    assert collapse_repeats(looped) == expected


@pytest.mark.parametrize(
    "text",
    [
        "धीरे धीरे टाइप करें",  # reduplication is grammatical Hindi
        "बार बार save करें",
        "हाँ जी हाँ जी बोलिए",  # a short phrase said twice
        "कल pay करूँगा",
        "",
    ],
)
def test_keeps_normal_speech(text: str) -> None:
    assert collapse_repeats(text) == text


def test_long_phrase_repeated_twice_collapses() -> None:
    phrase = "अब हम terminal में ls command type करेंगे"
    assert collapse_repeats(f"{phrase} {phrase}") == phrase


def test_partial_repeat_is_kept_when_text_continues() -> None:
    assert collapse_repeats("कि कि कि कि आप जानते") == "कि आप जानते"
    assert collapse_repeats("एक दो एक दो एक दो एक तीन") == "एक दो एक तीन"


def test_nested_loop_reaches_a_fixed_point() -> None:
    assert collapse_repeats("a a a b " * 3 + "c") == "a b c"


def test_word_cap_scales_with_audio() -> None:
    words = " ".join(f"w{i}" for i in range(50))
    assert len(cap_words(words, 2.0).split()) == 12
    assert len(cap_words(words, 0.5).split()) == 8  # a floor for very short clips
    assert cap_words("कल pay करूँगा", 1.0) == "कल pay करूँगा"


def test_guard_collapses_then_caps() -> None:
    looped = " ".join(f"w{i}" for i in range(20)) + " अगर" * 100
    assert guard_loops(looped, 2.0).split() == [f"w{i}" for i in range(12)]
    assert guard_loops(looped, 30.0).split()[-1] == "अगर"
