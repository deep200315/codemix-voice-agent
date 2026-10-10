import pytest

from codemix.text.transliterate import delete_schwa, latin_key, scoring_key


def test_final_schwa_deleted() -> None:
    assert delete_schwa("कल") == "कल्"


def test_single_aksara_word_keeps_schwa() -> None:
    assert delete_schwa("न") == "न"


def test_medial_schwa_deleted_between_vowels() -> None:
    assert delete_schwa("करना") == "कर्ना"
    assert delete_schwa("समझना") == "समझ्ना"


@pytest.mark.parametrize(
    ("native", "roman"),
    [
        ("कल", "kal"),
        ("कल", "Kal"),
        ("बात", "baat"),
        ("करना", "karna"),
        ("समझना", "samajhna"),
        ("है", "hai"),
        ("दूंगा", "doonga"),
        ("हिंदी", "hindi"),
        ("चलो", "chalo"),
        ("फ़ायदा", "phayda"),
        ("ज़रूर", "jaroor"),
        ("पक्का", "pakka"),
        ("కాదు", "kaadu"),
        ("చెప్పు", "cheppu"),
        ("డబ్బులు", "dabbulu"),
    ],
)
def test_native_and_roman_share_a_key(native: str, roman: str) -> None:
    assert scoring_key(native) == scoring_key(roman)


def test_latin_key_is_idempotent() -> None:
    k = latin_key("doonga")
    assert latin_key(k) == k


def test_digits_pass_through() -> None:
    assert scoring_key("500") == "500"
