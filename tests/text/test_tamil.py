import re
import unicodedata

import pytest

from codemix.components.tts.frontend import spoken_form
from codemix.domain.enums import Lang
from codemix.text.romanize import romanize
from codemix.text.tamil import romanize_tamil, to_tamil
from codemix.text.tamil_words import TANGLISH_SPELLINGS


@pytest.mark.parametrize(
    ("tamil", "latin"),
    [
        ("பண்ணுங்க", "pannunga"),  # ங்க is "ng"
        ("இல்லை", "illai"),
        ("கொஞ்சம்", "konjam"),  # ச after ஞ is "j"
        ("தெரியும்", "theriyum"),
        ("கட்டணும்", "kattanum"),  # doubled stops are voiceless
        ("நாளைக்கு", "naalaikku"),
        ("சொல்லுங்க", "sollunga"),  # ச at the start is "s"
        ("கண்டிப்பா", "kandippaa"),  # voiced after a nasal; a final long ā stays long
        ("ரொம்ப", "romba"),
        ("வந்து", "vandhu"),
        ("அது", "adhu"),  # voiced between vowels
        ("மகன்", "magan"),
        ("படம்", "padam"),
        ("காசு", "kaasu"),
        ("பச்சை", "pachai"),  # ச்ச is "ch"
        ("நன்றி", "nandri"),  # ன்ற is "ndr"
        ("குற்றம்", "kutram"),  # ற்ற is "tr"
        ("எடுத்து", "edutthu"),
        ("பார்த்து", "paartthu"),
        ("ஃபோன்", "fon"),  # ஃப is "f"
        ("ஏன்", "yen"),  # not "en", which is என் ("my")
    ],
)
def test_romanize_tamil_voices_stops_by_position(tamil: str, latin: str) -> None:
    assert romanize_tamil(tamil) == latin


@pytest.mark.parametrize(
    ("latin", "tamil"),
    [
        # the word list: what the rules cannot know (ள, ண, short e)
        ("pannunga", "பண்ணுங்க"),
        ("illai", "இல்லை"),
        ("konjam", "கொஞ்சம்"),
        ("theriyum", "தெரியும்"),
        ("naalaikku", "நாளைக்கு"),
        ("kandippa", "கண்டிப்பா"),
        ("Venum", "வேணும்"),  # any case
        # the rules alone
        ("padam", "படம்"),
        ("magan", "மகன்"),
        ("thangam", "தங்கம்"),
        ("kutram", "குற்றம்"),
        ("vetri", "வெற்றி"),
        ("sollanum", "சொல்லணும்"),  # final -num is ணும்
        ("kattanumnu", "கட்டணும்னு"),
        ("veettukku", "வீட்டுக்கு"),
        ("paartthu", "பார்த்து"),
        ("pachai", "பச்சை"),
        ("kaasu", "காசு"),
        ("vandhaanga", "வந்தாங்க"),
        ("podhum", "போதும்"),  # o is long before a single consonant
        ("varuvom", "வருவோம்"),
    ],
)
def test_to_tamil_spells_tanglish(latin: str, tamil: str) -> None:
    assert to_tamil(latin) == tamil


def test_every_listed_spelling_round_trips() -> None:
    """Each Tamil spelling in the list is reached again from its own romanization."""
    for latin, tamil in TANGLISH_SPELLINGS.items():
        assert TANGLISH_SPELLINGS.get(romanize_tamil(tamil)) == tamil, (latin, tamil)
        assert unicodedata.is_normalized("NFC", tamil), latin


# Caller-style Tamil (loan and delivery calls), as Whisper writes it: Tamil script with some
# English loanwords in Tamil letters and some in Latin.
ROUND_TRIP_SENTENCES = """\
நான் நாளைக்கு EMI கட்டிடுவேன்.
சம்பளம் இன்னும் வரல, கொஞ்சம் டைம் வேணும்.
எனக்கு இந்த மாசம் கட்ட முடியல.
நான் ஏற்கனவே பேமெண்ட் பண்ணிட்டேன்.
எவ்ளோ அமவுண்ட் கட்டணும்னு சொல்லுங்க.
லேட் ஃபீ ஏன் போட்டீங்க?
அடுத்த வாரம் கண்டிப்பா கட்டிடுவேன்.
என் ஆர்டர் இன்னும் வரல, எப்போ வரும்?
டெலிவரி பையன் வீட்டுக்கு வந்தாரா?
பார்சல் உடைஞ்சு வந்திருக்கு, ரீஃபண்ட் வேணும்.
நான் வீட்ல இல்ல, நாளைக்கு டெலிவரி பண்ணுங்க.
அட்ரஸ் மாத்தணும், லேண்ட்மார்க் சொல்றேன்.
ஓடிபி யாருக்கும் சொல்லக்கூடாது இல்லையா?
ஆமா, நான் தான் பேசுறேன்.
சரி, புரியுது, நன்றி.
அம்மா ஆஸ்பத்திரில இருக்காங்க, ரொம்ப கஷ்டமா இருக்கு.
வேலை போச்சு, இப்போ பணம் இல்ல.
பாதி அமவுண்ட் இப்போ கட்டலாமா?
யூபிஐ மூலமா கட்டலாமா?
ஆப்ல பேமெண்ட் ஆப்ஷன் தெரியல.
திரும்ப திரும்ப கால் பண்ணாதீங்க.
மேனேஜர் கிட்ட பேசணும்.
உங்க பேர் என்ன?
இந்த லோன் நான் எடுக்கவே இல்ல.
கேஷ் ஆன் டெலிவரி தான் வேணும்.
ரிட்டர்ன் பிக்அப் எப்போ வருவாங்க?
நாளைக்கு காலைல பத்து மணிக்கு கூப்பிடுங்க.
என் அக்கவுண்ட்ல பணம் இல்லாததால ஆட்டோ டெபிட் பவுன்ஸ் ஆயிடுச்சு.
இப்போ கொஞ்சம் பிஸியா இருக்கேன், அப்புறம் பேசலாம்.
கவலைப்படாதீங்க, நான் கட்டிடுறேன்.
""".splitlines()
_TAMIL_WORD = re.compile("[஀-௿]+")


def _words(text: str) -> list[str]:
    return re.sub(r"[.,?!]", " ", unicodedata.normalize("NFC", text)).split()


def test_tamil_survives_romanization_and_the_voice_front_end() -> None:
    """Tamil script -> the model's romanized text -> the voice's Tamil script, word by word.

    Measured 2026-11-03: 131 of 134 Tamil words come back unchanged. The misses are real
    ambiguities of casual spelling: போட்டீங்க (long o before a double), பிஸியா (ஸ vs ச)
    and ரீஃபண்ட் (read as "refund", spelled back the lexicon's way, ரிஃபண்ட்). Words with a
    case ending on an English stem (ஆப்ல, அக்கவுண்ட்ல) go through "app-la" and back.
    """
    total = same = 0
    for sentence in ROUND_TRIP_SENTENCES:
        latin = romanize(sentence)
        assert not _TAMIL_WORD.search(latin), latin
        back = spoken_form(
            latin,
            Lang.TA_EN,
            transliterate=True,
            loanwords=True,
            spell_remaining=True,
            verbalize_numbers=False,
        )
        before, after = _words(sentence), _words(back)
        assert len(before) == len(after), (sentence, back)
        for a, b in zip(before, after, strict=True):
            if _TAMIL_WORD.fullmatch(a):
                total += 1
                same += a == b
    assert total == 134
    assert same / total >= 0.95, f"{same}/{total}"


def test_loanwords_with_case_endings_survive_both_ways() -> None:
    assert romanize("லோனை க்ளோஸ் பண்ணலாம், ஆப்ல பேமெண்ட் பண்ணுங்க") == (
        "loan-ai close pannalaam, app-la payment pannunga"
    )
    assert romanize("டெலிவரிக்கு யாரு வருவாங்க") == "delivery-kku yaaru varuvaanga"
    spoken = spoken_form(
        "Loan-ai app-la close pannalam, EMI-kku auto-debit irukku.",
        Lang.TA_EN,
        transliterate=True,
        loanwords=True,
        spell_remaining=True,
    )
    assert spoken == "லோனை ஆப்ல க்ளோஸ் பண்ணலாம், ஈஎம்ஐக்கு ஆடோ டெபிட் இருக்கு."
