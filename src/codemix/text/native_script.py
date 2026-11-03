"""Romanized Hinglish / Tenglish / Tanglish words -> Devanagari / Telugu / Tamil script, for TTS.

`to_native_script` converts only words in the romanized lexicon (`codemix.text.romanized`), so
English words, names and acronyms stay in Latin: the code-mixed form Indic voices and Parler
prompts expect. `spell_remaining` is the complement for after the loanword lexicon has spelled
the English: whatever is still Latin is read as Indic.
All-caps acronyms are never converted even when the lexicon has a homograph: "EMI" is not the
Telugu "emi" (ఏమి, "what"), which the Telugu voice used to say.
Casual spellings are read as ITRANS (Hindi) or OPTITRANS_DRAVIDIAN (Telugu, which can
write short e/o) after a few rules plus a short exception list. Tamil has its own rules
(`text/tamil.py`): sanscript writes k/g, t/d, p/b with one Tamil letter but cannot tell
ல/ள or ன/ண/ந apart, and `tamil_words` lists the frequent words the rules miss.
Unlike `transliterate.py` (scoring only) the output is meant to be heard, not compared.
Known gaps: casual romanization drops retroflex vs dental (t/ṭ, d/ḍ), Telugu short vs long
e/o, and most medial vowel length ("bataiye" -> बतैये, not बताइए).
"""

import re
from collections.abc import Callable

from indic_transliteration import sanscript

from codemix.domain.enums import Lang
from codemix.text.romanized import is_romanized_indic
from codemix.text.tamil import to_tamil

# Leading punctuation, one ASCII word, trailing punctuation: "Ji," -> ("", "Ji", ",").
_TOKEN = re.compile(r"^([^\w]*)([A-Za-z]+)([^\w]*)$")
_WHITESPACE = re.compile(r"(\s+)")

_HINDI_EXCEPTIONS = {
    "nahi": "नहीं",
    "nahin": "नहीं",
    "mein": "में",
    "hum": "हम",
    "humein": "हमें",
    "theek": "ठीक",
    "thik": "ठीक",
    "kyun": "क्यों",
    "kyunki": "क्योंकि",
    "kuch": "कुछ",
    "accha": "अच्छा",
    "acha": "अच्छा",
    "thoda": "थोड़ा",
    "thodi": "थोड़ी",
    "pehle": "पहले",
    "yeh": "यह",
    "woh": "वो",
    "toh": "तो",
    "bhai": "भाई",
    "chahiye": "चाहिए",
    "yahan": "यहाँ",
    "kahan": "कहाँ",
}

_TELUGU_EXCEPTIONS = {
    "garu": "గారు",
    "chala": "చాలా",
    "chaala": "చాలా",
    "ga": "గా",
    "kuda": "కూడా",
    "kooda": "కూడా",
    "ela": "ఎలా",
    "eppudu": "ఎప్పుడు",
    "ippudu": "ఇప్పుడు",
    "appudu": "అప్పుడు",
    "oka": "ఒక",
    "okka": "ఒక్క",
    "koncham": "కొంచెం",
    "konchem": "కొంచెం",
    "telusu": "తెలుసు",
    "cheppandi": "చెప్పండి",
    "kattali": "కట్టాలి",
    "evaru": "ఎవరు",
}

# Hindi: a final n after a long vowel is a nasal ("hain" -> हैं), final a/i are long.
_HI_NASAL = re.compile(r"(aa|ii|ee|oo|uu|ai|e|o)n$")
_HI_LONG_A = re.compile(r"(?<!a)a$")
_HI_LONG_I = re.compile(r"(?<![ai])i$")
# Telugu (written for OPTITRANS_DRAVIDIAN, where e/o are short and E/O long): "th"/"dh" are
# the plain dentals; a double "tt" is retroflex ("kattu", "pettu"); the "-andi" ending
# ("cheyandi") is retroflex; e/o are long ("peru", "ledu", "sare") except before a double
# consonant or a nasal cluster ("cheppanu", "enduku", "oddu"); a nasal before a stop or a
# final m is an anusvara.
_TE_ANDI = re.compile(r"andi$")
_TE_ANUSVARA = re.compile(r"[nm](?=[kgcjtdpbTD])|m$")
_TE_LONG_VOWELS = (("ee", "I"), ("oo", "U"), ("aa", "A"))
_TE_SHORT_EO = re.compile(r"[EO](?=([bcdfghjklpqrstvwxyzTD])\1|[nm][bcdfghjklpqrstvwxyzTD])")


def _hindi_itrans(word: str) -> str:
    return _HI_LONG_I.sub("ii", _HI_LONG_A.sub("aa", _HI_NASAL.sub(r"\1M", word)))


def _telugu_itrans(word: str) -> str:
    plain = word.replace("th", "t").replace("dh", "d")
    for a, b in _TE_LONG_VOWELS:
        plain = plain.replace(a, b)
    plain = _TE_ANDI.sub("aMDi", plain.replace("tt", "TT"))
    plain = _TE_SHORT_EO.sub(
        lambda m: m.group(0).lower(), plain.replace("e", "E").replace("o", "O")
    )
    return _TE_ANUSVARA.sub("M", plain)


_RULES: dict[Lang, tuple[dict[str, str], Callable[[str], str], str, str]] = {
    Lang.HI_EN: (_HINDI_EXCEPTIONS, _hindi_itrans, sanscript.ITRANS, sanscript.DEVANAGARI),
    Lang.TE_EN: (
        _TELUGU_EXCEPTIONS,
        _telugu_itrans,
        sanscript.OPTITRANS_DRAVIDIAN,
        sanscript.TELUGU,
    ),
}
_VIRAMAS = "्్"


def word_to_native(word: str, lang: Lang) -> str:
    """One romanized Hindi (hi-en), Telugu (te-en) or Tamil (ta-en) word in its native script."""
    if lang is Lang.TA_EN:
        return to_tamil(word)
    exceptions, to_itrans, scheme, script = _RULES[lang]
    key = word.lower()
    if key in exceptions:
        return exceptions[key]
    native: str = sanscript.transliterate(to_itrans(key), scheme, script)
    return native.rstrip(_VIRAMAS)  # spelled without a final virama; the schwa is not spoken


def _is_acronym(word: str) -> bool:
    return len(word) > 1 and word.isupper()


def _indic_word(token: str, lang: Lang) -> re.Match[str] | None:
    match = _TOKEN.match(token)
    if match is None or _is_acronym(match.group(2)):
        return None
    return match if is_romanized_indic(match.group(2), lang) else None


def romanized_tokens(text: str, lang: Lang) -> list[str]:
    """The words `to_native_script` converts, without their punctuation."""
    return [m.group(2) for tok in text.split() if (m := _indic_word(tok, lang))]


def _convert(token: str, lang: Lang) -> str:
    match = _indic_word(token, lang)
    if match is None:
        return token
    lead, word, trail = match.groups()
    return f"{lead}{word_to_native(word, lang)}{trail}"


def to_native_script(text: str, lang: Lang) -> str:
    """Write the romanized Indic words of `text` in native script; keep everything else."""
    return "".join(_convert(part, lang) for part in _WHITESPACE.split(text))


def _convert_remaining(token: str, lang: Lang) -> str:
    match = _TOKEN.match(token)
    if match is None or _is_acronym(match.group(2)):
        return token
    lead, word, trail = match.groups()
    return f"{lead}{word_to_native(word, lang)}{trail}"


def spell_remaining(text: str, lang: Lang) -> str:
    """Read every Latin word still left as romanized Indic and write it in native script.

    Runs after `to_native_script` and the loanword lexicon have taken the words they know,
    so what remains is Tenglish/Hinglish the small lexicon misses ("kattesthe", "meeda") or
    a name; read as English by an Indic voice those come out as letter salad. Acronyms and
    tokens with digits ("EMI", "18th") stay as they are.
    """
    return "".join(_convert_remaining(part, lang) for part in _WHITESPACE.split(text))
