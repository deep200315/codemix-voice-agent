"""Digit and currency normalization."""

import re

_NATIVE_DIGITS = {
    **{0x0966 + i: str(i) for i in range(10)},  # Devanagari ०-९
    **{0x0C66 + i: str(i) for i in range(10)},  # Telugu ౦-౯
    **{0x0BE6 + i: str(i) for i in range(10)},  # Tamil ௦-௯
}
_GROUPING = re.compile(r"(?<=\d),(?=\d)")
_AMOUNT = r"(\d[\d,]*(?:\.\d+)?)"
_CURRENCY_PREFIX = re.compile(rf"(?:₹|\b(?:rs\.?|inr)(?=\s*\d))\s*{_AMOUNT}", re.IGNORECASE)
_CURRENCY_SUFFIX = re.compile(rf"{_AMOUNT}\s*/-")


def native_digits_to_ascii(text: str) -> str:
    return text.translate(_NATIVE_DIGITS)


def strip_digit_grouping(text: str) -> str:
    """'1,50,000' -> '150000' (Indian and Western grouping)."""
    return _GROUPING.sub("", text)


def normalize_currency(text: str) -> str:
    """'₹2,000', 'Rs. 2000', 'INR 2000', '2000/-' -> '2000 rupees'."""

    def amount(m: re.Match[str]) -> str:
        return f"{strip_digit_grouping(m.group(1))} rupees"

    text = _CURRENCY_PREFIX.sub(amount, text)
    return _CURRENCY_SUFFIX.sub(amount, text)
