import pytest

from codemix.domain.enums import Lang
from codemix.text.native_script import (
    romanized_tokens,
    spell_remaining,
    to_native_script,
    word_to_native,
)

HINGLISH = "Ji, main samajh sakti hoon. Aap EMI kab tak pay kar payenge?"


def test_only_lexicon_words_are_selected() -> None:
    assert romanized_tokens(HINGLISH, Lang.HI_EN) == [
        "Ji",
        "main",
        "samajh",
        "sakti",
        "hoon",
        "Aap",
        "kab",
        "tak",
        "kar",
    ]


def test_selection_depends_on_the_language_pair() -> None:
    assert romanized_tokens("Meeru repu kattali andi", Lang.TE_EN) == [
        "Meeru",
        "repu",
        "kattali",
        "andi",
    ]
    assert romanized_tokens("Meeru repu kattali andi", Lang.HI_EN) == []


@pytest.mark.parametrize(
    "token",
    ["EMI", "pay", "Priya", "auto-debit", "₹6,800", "10", "Rs.500", "aap's", "आप", "UPI"],
)
def test_english_names_numbers_and_mixed_tokens_are_left_alone(token: str) -> None:
    assert romanized_tokens(token, Lang.HI_EN) == []
    assert to_native_script(token, Lang.HI_EN) == token


def test_hinglish_line_keeps_english_and_punctuation() -> None:
    assert to_native_script(HINGLISH, Lang.HI_EN) == (
        "जी, मैं समझ सक्ती हूं. आप EMI कब तक pay कर payenge?"  # सक्ती sounds like सकती
    )


def test_native_script_text_is_unchanged() -> None:
    line = "आपकी EMI कल due है।"
    assert to_native_script(line, Lang.HI_EN) == line


def test_whitespace_is_preserved() -> None:
    assert to_native_script("  aap\n\tkab  ", Lang.HI_EN) == "  आप\n\tकब  "


@pytest.mark.parametrize(
    ("word", "native"),
    [
        ("abhi", "अभी"),  # final i is long
        ("pakka", "पक्का"),  # final a is long
        ("hua", "हुआ"),
        ("koi", "कोई"),
        ("hai", "है"),  # but not the ai diphthong
        ("samajh", "समझ"),  # no trailing virama
        ("hain", "हैं"),  # final n after a long vowel is a nasal
        ("kaun", "कौन"),
        ("din", "दिन"),
        ("Shukriya", "शुक्रिया"),
        ("nahi", "नहीं"),  # exceptions
        ("theek", "ठीक"),
        ("mein", "में"),
    ],
)
def test_hindi_spelling_rules(word: str, native: str) -> None:
    assert word_to_native(word, Lang.HI_EN) == native


@pytest.mark.parametrize(
    ("word", "native"),
    [
        ("meeru", "మీరు"),
        ("undi", "ఉంది"),  # n before a consonant is an anusvara
        ("bhayam", "భయం"),  # so is a final m
        ("jeetham", "జీతం"),  # th is the plain dental t
        ("ledhu", "లేదు"),
        ("andi", "అండి"),  # the -andi ending is retroflex
        ("cheyandi", "చేయండి"),
        ("garu", "గారు"),  # exception
        ("peru", "పేరు"),  # e/o are long by default ("ledu", "sare", "kosam")...
        ("sare", "సరే"),
        ("kosam", "కోసం"),
        ("cheppanu", "చెప్పను"),  # ...and short before a double consonant...
        ("oddu", "ఒద్దు"),
        ("pettandi", "పెట్టండి"),  # (a double t is retroflex)
        ("enduku", "ఎందుకు"),  # ...or a nasal cluster
        ("kontha", "కొంత"),
        ("evaru", "ఎవరు"),  # exception: a short e before a single consonant
    ],
)
def test_telugu_spelling_rules(word: str, native: str) -> None:
    assert word_to_native(word, Lang.TE_EN) == native


def test_telugu_line() -> None:
    assert to_native_script("Sare andi, payment pending undi.", Lang.TE_EN) == (
        "సరే అండి, payment pending ఉంది."
    )


@pytest.mark.parametrize("lang", list(Lang))
def test_acronyms_stay_latin_even_with_a_lexicon_homograph(lang: Lang) -> None:
    # "emi" is the Telugu word for "what" (ఏమి); EMI is the acronym the agent says all day.
    out = to_native_script("EMI 2 months pending, UPI se pay karo, ga", lang)
    assert out.startswith("EMI 2 months pending, UPI ")
    assert "ఏమి" not in out and "ईएमआई" not in out


def test_spell_remaining_reads_every_leftover_latin_word_as_indic() -> None:
    # After the lexicons: Tenglish the small lexicon misses, and a name, are Indic too.
    out = spell_remaining("ki kattesthe aa meeda vishayam 18th EMI Tanush, sare?", Lang.TE_EN)
    assert out == "కి కట్టేస్తే ఆ మీద విశయం 18th EMI తనుశ, సరే?"
    assert spell_remaining("aap kal paas aaiye 18th EMI", Lang.HI_EN) == "आप कल पास आइये 18th EMI"
    assert spell_remaining("ఇప్పుడు 500 EMI", Lang.TE_EN) == "ఇప్పుడు 500 EMI"  # nothing left to do


def test_tanglish_words_are_written_in_tamil_script() -> None:
    from codemix.components.tts.frontend import spoken_form

    text = "Sari nga, naalaikku EMI kattunga. Konjam time venum na sollunga."
    native = to_native_script(text, Lang.TA_EN)
    assert native == "சரி ங்க, நாளைக்கு EMI கட்டுங்க. கொஞ்சம் time வேணும் na சொல்லுங்க."
    spoken = spoken_form(text, Lang.TA_EN, transliterate=True, loanwords=True, spell_remaining=True)
    assert spoken == "சரி ங்க, நாளைக்கு ஈஎம்ஐ கட்டுங்க. கொஞ்சம் டைம் வேணும் ந சொல்லுங்க."
