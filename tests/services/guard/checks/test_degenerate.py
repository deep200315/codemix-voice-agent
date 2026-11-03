import pytest

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext
from codemix.services.guard.checks.degenerate import DegenerateCheck
from codemix.text.romanize import has_native_script, romanize

# Two consecutive replies from a live Telugu call that the guard used to let through.
TELUGU_GIBBERISH = "మేన్మీ మేము మేటాం, మేచా మేటాం. ఇటే మే మే మే."
LATIN_LOOP = "Ee EMI ki payment adaganu, adi adi. Malli cheppina adi adi, adi adi, adi adi."
# An excerpt of a large-model reply in the router pairs (data/router/pairs.jsonl).
LARGE_LOOP = "Sahaj Finance cheppandi cheppamuduru, cheppamuduru cheppamuduru cheppamuduru."
FRESH = "write a fresh, short reply with no repetition"


def _check(text: str, check: DegenerateCheck | None = None) -> Violation | None:
    v = (check or DegenerateCheck()).check(AgentReply(text=text), GuardContext())
    assert v is None or v.kind is ViolationKind.DEGENERATE
    return v


@pytest.mark.parametrize(
    ("text", "phrase", "count"),
    [
        (LATIN_LOOP, "adi adi", 3),
        ("mee mee mee andi, EMI kattandi please", "mee", 3),
        ("OK ok, Ok! Theek hai", "ok", 3),  # case and punctuation are ignored
        ("kal pay karo kal pay karo kal pay karo", "kal pay karo", 3),
        (LARGE_LOOP, "cheppamuduru", 4),
    ],
)
def test_phrase_repeated_back_to_back_is_flagged(text: str, phrase: str, count: int) -> None:
    v = _check(text)
    assert v is not None and v.evidence == phrase
    assert v.message == f"repeated '{phrase}' {count} times: {FRESH}"


def test_message_for_the_live_loop_tells_the_model_what_to_do() -> None:
    v = _check(LATIN_LOOP)
    assert v is not None
    assert v.message == "repeated 'adi adi' 3 times: write a fresh, short reply with no repetition"


def test_max_repeat_sets_how_many_repeats_make_a_loop() -> None:
    assert _check("haan haan", DegenerateCheck(max_repeat=3)) is None
    v = _check("haan haan", DegenerateCheck(max_repeat=2))
    assert v is not None and v.evidence == "haan"


def test_a_few_words_recycled_is_flagged_as_low_diversity() -> None:
    text = "EMI kattandi EMI kattandi andi, EMI kattandi EMI kattandi"  # no phrase 3x in a row
    v = _check(text)
    assert v is not None
    assert v.message == f"only 3 different words in 9: {FRESH}"
    assert v.evidence == "EMI kattandi EMI kattandi andi, EMI kattandi EMI"


def test_low_diversity_needs_min_words() -> None:
    assert _check("adi idi adi idi adi") is None  # 2 distinct of 5, but under 6 words
    assert _check("adi idi adi idi adi", DegenerateCheck(min_words=5)) is not None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "మేన్మీ మేము మేటాం, మేచా మేటాం.",
            "written in Telugu script: write Telugu words in Latin letters (romanized Tenglish)",
        ),
        (
            "मैं आपकी बात समझती हूँ, कृपया 18 तारीख तक भुगतान करें",
            "written in Devanagari script: write Hindi words in Latin letters (romanized Hinglish)",
        ),
        (
            "நான் உங்க EMI பத்தி பேசணும், நாளைக்கு கட்டுங்க",
            "written in Tamil script: write Tamil words in Latin letters (romanized Tanglish)",
        ),
        (
            "EMI ఈ నెల 18th కట్టండి please",  # exactly half: the share is "at least"
            "written in Telugu script: write Telugu words in Latin letters (romanized Tenglish)",
        ),
    ],
)
def test_reply_mostly_in_native_script_is_flagged(text: str, message: str) -> None:
    v = _check(text)
    assert v is not None and v.message == message
    assert v.evidence == romanize(" ".join(text.split()[:8]))  # never quoted in native script
    assert not has_native_script(v.evidence)


def test_checks_run_in_order_script_repetition_diversity() -> None:
    # The message is pasted into the retry prompt, so a native-script reply is reported as
    # such (never quoted) before any loop in it, and loops are quoted romanized.
    v = _check(TELUGU_GIBBERISH)
    assert v is not None and v.message.startswith("written in Telugu script")
    assert v.evidence == "menmee memu metaam, mechaa metaam. ite may may"  # first 8 words
    v = _check("మేము మేటాం మేము మేటాం మేచా మేము మేటాం మేము")
    assert v is not None and v.message.startswith("written in Telugu script")
    v = _check("ok ok ok, ఒక సారి andi andi andi andi")  # 40% native: the loop is reported
    assert v is not None and v.message.startswith("repeated 'ok' 3 times")
    v = _check("EMI kattandi EMI kattandi andi, EMI kattandi EMI kattandi")
    assert v is not None and v.message.startswith("only 3 different words in 9")


@pytest.mark.parametrize(
    "text",
    [
        "18th ki kattandi. 18th ki kattesthe late fee undadu",  # the same phrase twice, apart
        # A logged live reply: clumsy, but no loop.
        "Sare andi. 18th ki kattesthe late fee undadu, 20th varaku kattesthe. "
        "18th ki kattesthe ippudu kattesthe?",
        "Sare andi, mee EMI 18th ki kattandi. Late fee undadu.",
        "Ji, main samajh sakti hoon. Aap kab tak payment kar payenge?",
        "Dheere dheere bhi chalega, bas 18th tak payment kar dijiye.",
        "haan haan",
        "Andi, mee EMI payment ఈ నెల 18th లోపు కట్టండి please",  # 40% native-script words
        "₹5,000 18 tarikh",
        "",
    ],
)
def test_ordinary_replies_pass(text: str) -> None:
    assert _check(text) is None
