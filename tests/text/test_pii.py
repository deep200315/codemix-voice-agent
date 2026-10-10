# Every value below is an obviously fake test pattern, not real PII.
import pytest

from codemix.text.pii import PiiKind, find_pii, redact_pii


@pytest.mark.parametrize(
    "text",
    [
        "mera number 9876543210 hai",
        "call karo 98765 43210 pe",
        "number hai 98765-43210",
        "+91 98765 43210 pe call karna",
        "+919876543210",
        "09876543210 pe whatsapp",
        "987-654-3210",
    ],
)
def test_finds_indian_mobile(text: str) -> None:
    assert [m.kind for m in find_pii(text)] == [PiiKind.PHONE]


@pytest.mark.parametrize("text", ["aadhaar 1234 5678 9012 hai", "1234-5678-9012", "123456789012"])
def test_finds_aadhaar(text: str) -> None:
    assert [m.kind for m in find_pii(text)] == [PiiKind.AADHAAR]


def test_finds_pan_and_email() -> None:
    kinds = {m.kind for m in find_pii("PAN ABCDE1234F, mail test.user@example.com")}
    assert kinds == {PiiKind.PAN, PiiKind.EMAIL}


@pytest.mark.parametrize(
    "text",
    [
        "500 rupees kal de dunga",
        "EMI 2000 hai, total ₹1,50,000 baki",
        "Rs. 12,500/- due on 15/08/2026",
        "loan id 123456 aur 5 din",
        "1234 5678",  # too short for anything
        "5876543210",  # 10 digits but not a mobile prefix
    ],
)
def test_ignores_ordinary_amounts(text: str) -> None:
    assert find_pii(text) == []


def test_span_points_at_match() -> None:
    text = "number 98765 43210 hai"
    (m,) = find_pii(text)
    assert text[m.span[0] : m.span[1]] == "98765 43210"


def test_redact() -> None:
    out = redact_pii("call 9876543210 or mail a@example.com, PAN ABCDE1234F")
    assert out == "call <phone> or mail <email>, PAN <pan>"
    assert redact_pii("kal 500 de dunga") == "kal 500 de dunga"
