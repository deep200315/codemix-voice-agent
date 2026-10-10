import pytest

from codemix.text.numbers import native_digits_to_ascii, normalize_currency, strip_digit_grouping


def test_native_digits() -> None:
    assert native_digits_to_ascii("५०० aur ౨౦") == "500 aur 20"


def test_lakh_grouping_removed() -> None:
    assert strip_digit_grouping("1,50,000 aur 2,000") == "150000 aur 2000"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("₹500", "500 rupees"),
        ("₹ 2,000 de dunga", "2000 rupees de dunga"),
        ("Rs. 500", "500 rupees"),
        ("rs500", "500 rupees"),
        ("INR 1,50,000", "150000 rupees"),
        ("500/- bhej diye", "500 rupees bhej diye"),
        ("₹99.50", "99.50 rupees"),
    ],
)
def test_currency(raw: str, expected: str) -> None:
    assert normalize_currency(raw) == expected


def test_currency_does_not_touch_words() -> None:
    assert normalize_currency("hrs 5 aur rsvp") == "hrs 5 aur rsvp"
