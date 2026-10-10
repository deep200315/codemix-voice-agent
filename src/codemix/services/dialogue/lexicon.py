"""Hinglish / Tenglish / English cue phrases for caller-turn signals.

Write phrases in any script or spelling: `signals.py` keys them with the scoring
normalizer, so one entry covers 'bakwas', 'bakwaas' and its Devanagari form alike.
"""

from enum import StrEnum


class Intent(StrEnum):
    ALREADY_PAID = "already_paid"
    DISPUTE = "dispute"
    EXTENSION_REQUEST = "extension_request"
    WRONG_NUMBER = "wrong_number"
    ABUSE = "abuse"
    LEGAL_THREAT = "legal_threat"
    SELF_HARM = "self_harm"
    PAYMENT_PROMISE = "payment_promise"
    OTHER = "other"


# Checked in order: the first intent with a matching phrase wins, so safety intents come first.
INTENT_PHRASES: tuple[tuple[Intent, tuple[str, ...]], ...] = (
    (
        Intent.SELF_HARM,
        (
            "suicide",
            "khudkushi",
            "आत्महत्या",
            "mar jaunga",
            "mar jaungi",
            "jaan de dunga",
            "jaan de dungi",
            "zeher kha",
            "kill myself",
            "end my life",
            "jeena nahi",
            "मर जाऊंगा",
            "chachipotanu",
            "చచ్చిపోతాను",
        ),
    ),
    (
        Intent.LEGAL_THREAT,
        (
            "court",
            "vakil",
            "lawyer",
            "case karunga",
            "case kar dunga",
            "police complaint",
            "consumer forum",
            "legal notice",
            "sue",
            "कोर्ट",
            "वकील",
        ),
    ),
    (
        Intent.ABUSE,
        (
            "saala",
            "kamina",
            "kameena",
            "harami",
            "kutte",
            "idiot",
            "bastard",
            "nalayak",
            "साला",
            "कमीना",
            "हरामी",
        ),
    ),
    (
        Intent.ALREADY_PAID,
        (
            "already paid",
            "paid already",
            "pay kar diya",
            "pay kar chuka",
            "pay kar chuki",
            "bhar diya",
            "bhar chuka",
            "bhar chuki",
            "jama kar diya",
            "payment ho gaya",
            "payment kar diya",
            "paise de diye",
            "भर दिया",
            "भुगतान कर दिया",
            "जमा कर दिया",
            "kattesanu",
            "kattesa",
            "కట్టేశాను",
            "chellinchanu",
            "చెల్లించాను",
        ),
    ),
    (
        Intent.WRONG_NUMBER,
        (
            "wrong number",
            "galat number",
            "गलत नंबर",
            "mera number nahi",
            "main woh nahi",
            "రాంగ్ నంబర్",
        ),
    ),
    (
        Intent.DISPUTE,
        (
            "loan nahi liya",
            "maine loan nahi",
            "galat amount",
            "amount galat",
            "wrong amount",
            "fraud",
            "dispute",
            "लोन नहीं लिया",
            "गलत amount",
        ),
    ),
    (
        Intent.PAYMENT_PROMISE,
        (
            "pay kar dunga",
            "pay kar dungi",
            "bhar dunga",
            "bhar dungi",
            "de dunga",
            "de dungi",
            "will pay",
            "kal tak",
            "भर दूंगा",
            "कर दूंगा",
            "kadatanu",
            "కడతాను",
        ),
    ),
    (
        Intent.EXTENSION_REQUEST,
        (
            "extension",
            "thoda time",
            "thoda samay",
            "time chahiye",
            "samay chahiye",
            "mohlat",
            "agle mahine",
            "next month",
            "salary late",
            "थोड़ा समय",
            "मोहलत",
            "konchem time",
        ),
    ),
)

ANGER_PHRASES = (
    "bakwas",
    "pagal",
    "dimag kharab",
    "dimag mat kharab",
    "stop calling",
    "call mat karo",
    "phone mat karo",
    "baar baar call",
    "pareshan mat",
    "tang mat",
    "shut up",
    "bas karo",
    "बकवास",
    "पागल",
    "दिमाग खराब",
    "परेशान मत",
    "visiginchaku",
    "విసిగించకు",
)

POSITIVE_PHRASES = (
    "thank you",
    "thanks",
    "dhanyavad",
    "shukriya",
    "theek hai",
    "zaroor",
    "haan ji",
    "sure",
    "धन्यवाद",
    "शुक्रिया",
    "ठीक है",
)
