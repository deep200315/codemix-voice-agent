import pytest

from codemix.services.dialogue.signals import Intent, detect_signals


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Maine pehle hi pay kar diya hai", Intent.ALREADY_PAID),
        ("maine pichhle hafte bhar diya tha", Intent.ALREADY_PAID),
        ("मैंने पहले ही भर दिया है", Intent.ALREADY_PAID),
        ("I already paid last week", Intent.ALREADY_PAID),
        ("nenu already kattesanu andi", Intent.ALREADY_PAID),
        ("నేను ఆల్రెడీ కట్టేశాను", Intent.ALREADY_PAID),
        ("naan already kattiten nga", Intent.ALREADY_PAID),
        ("நான் ஏற்கனவே கட்டிட்டேன்", Intent.ALREADY_PAID),
        ("salary varala, konjam time venum", Intent.EXTENSION_REQUEST),
        ("next week kandippa kattiduven", Intent.PAYMENT_PROMISE),
        ("unga mela case poduven", Intent.LEGAL_THREAT),
        ("Sorry, wrong number", Intent.WRONG_NUMBER),
        ("यह गलत नंबर है", Intent.WRONG_NUMBER),
        ("maine koi loan nahi liya", Intent.DISPUTE),
        ("मैंने कोई लोन नहीं लिया", Intent.DISPUTE),
        ("salary late aayi hai, thoda time chahiye", Intent.EXTENSION_REQUEST),
        ("मुझे थोड़ा समय चाहिए", Intent.EXTENSION_REQUEST),
        ("next week tak pay kar dunga", Intent.PAYMENT_PROMISE),
        ("main court mein case karunga", Intent.LEGAL_THREAT),
        ("मैं वकील से बात करूंगा", Intent.LEGAL_THREAT),
        ("main mar jaunga", Intent.SELF_HARM),
        ("saala har din call karta hai", Intent.ABUSE),
        ("haan ji boliye", Intent.OTHER),
    ],
)
def test_intent_across_scripts_and_spellings(text: str, intent: Intent) -> None:
    assert detect_signals(text).intent is intent


@pytest.mark.parametrize(
    "text",
    [
        "kya bakwaas hai yeh",
        "kya bakwas hai yeh",
        "क्या बकवास है",
        "aap pagal ho kya",
        "mera dimag kharab mat karo",
        "मेरा दिमाग खराब मत करो",
        "Stop calling me",
    ],
)
def test_anger_devanagari_and_romanized(text: str) -> None:
    s = detect_signals(text)
    assert s.angry
    assert s.sentiment < 0


def test_calm_turn_is_not_angry() -> None:
    s = detect_signals("theek hai ji, dhanyavad")
    assert not s.angry
    assert s.sentiment > 0


def test_safety_intent_wins_over_others() -> None:
    assert detect_signals("pay kar diya, ab court jaunga").intent is Intent.LEGAL_THREAT


def test_matches_whole_tokens_only() -> None:
    assert detect_signals("suede jacket").intent is Intent.OTHER  # not "sue"
