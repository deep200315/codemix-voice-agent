"""Numbers in an agent reply -> the Hindi / Telugu / Tamil words a caller expects to hear.

The dialogue LLM writes amounts, dates and durations as digits ("₹2,500", "18th ki",
"14 rojulu", "2%"). Indic Parler-TTS and IndicF5 read digits as written, in English, or
garble them, so `verbalize_numbers` spells them out before synthesis
(`components/tts/frontend.spoken_form`, its first step).

Design: the words are emitted directly in the voice's native script, not as romanized words
for `native_script.to_native_script` to convert. The romanized route cannot spell numbers
right: the romanized lexicon has no number words, and the rule-based fallback
(`native_script.word_to_native`) loses what casual romanization drops: "paanch" -> पान्च
(पाँच), "gyarah" -> ग्यरह (ग्यारह), "karod" -> करोद (करोड़), "rendu" -> రెందు (రెండు),
"okati" -> ఓకతి (ఒకటి), "nalugu" -> నలుగు (నాలుగు). Number words are a closed set, so a
hand-checked native table is exact; the later front-end steps only touch Latin tokens, so the
native words pass through them unchanged. English words around the numbers ("5 November",
"2 working days") stay Latin for the loanword lexicon to spell.

Everything language-specific is in one `NumberTable` per language (`TABLES`); Tamil was the
third table. What the tables encode:

* Hindi 0-99 are irregular and listed whole. Telugu 0-99 are tens + units ("ఇరవై ఒకటి").
* Indian grouping: hundreds, thousands, lakhs, crores ("1,50,000" = one lakh fifty thousand).
* Telugu combining forms: a scale word takes its oblique form when more follows or a noun
  comes after the number (2500 = రెండు వేల ఐదు వందలు; 2500 rupees = రెండు వేల ఐదు వందల
  రూపాయలు), 100 plus a remainder is నూట (150 = నూట యాభై), and one before a noun is ఒక
  (ఒక రోజు; ఒక్క inside a compound: ఇరవై ఒక్క వేలు). Hindi needs none of this.
* Tamil: 21-99 are the tens' combining form + the unit (இருபத்து ஐந்து); hundreds and
  thousands fuse with their multiplier (ஐந்நூறு, இரண்டாயிரம், இருபத்து ஓராயிரம்) and take a
  combining form when more follows (2,500 = இரண்டாயிரத்து ஐந்நூறு; 150 = நூற்று ஐம்பது;
  1,50,000 = ஒரு லட்சத்து ஐம்பதாயிரம்), one before a noun is ஒரு, and a date day is the
  -ஆம் form (18th = பதினெட்டாம் தேதி) while "5th EMI" is ஐந்தாவது.
* Classes, from a survey of the agent's replies (data/synth, results/*/raw, the KB):
  durations, ₹ amounts, date ordinals ("18th" -> Hindi "अठारह तारीख", Telugu "పద్దెనిమిదవ
  తేదీ"), small counts, percentages, "12 tareekh", times ("8 baje", "7 pm", "10:30"),
  ranges ("2-3 din"), "3-day", Telugu "4va" ordinals, decimals (₹2,500.50 -> rupees and
  paise), lakh/crore words, dd/mm/yyyy dates (the month stays an English word, as callers
  say it), and identifiers read digit by digit: 7+ digits, phone-like dash groups, and
  numbers right after "number", "reference", "OTP" and the like.

English stays English: with no language, or in a sentence that is plainly English (three or
more Latin words, none of them romanized Hindi/Telugu, at least one English function word),
digits are kept as written. Idempotent: the output has no ASCII digits left to convert
except in kept English sentences and alphanumeric tokens ("ABCDE1234F", left alone).
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from codemix.domain.enums import Lang
from codemix.text.numbers import native_digits_to_ascii
from codemix.text.romanized import is_romanized_indic


def _split(words: str) -> tuple[str, ...]:
    return tuple(words.split())


@dataclass(frozen=True)
class Scale:
    """One power word (hundred, thousand, lakh, crore) in its forms.

    `one*` is exactly one of it: alone at the end, before a noun, or with more after it
    (Telugu 100 = వంద, 100 rupees = వంద రూపాయలు, 150 = నూట యాభై). `many*` follows a
    multiplier: at the end, or joined (more after it, or a noun: రెండు వందలు / రెండు వందల).
    """

    value: int
    one: str
    one_before_noun: str
    one_before_more: str
    many: str
    many_joined: str
    many_before_noun: str | None = None  # None = many_joined (Telugu); Tamil keeps `many`
    # Multipliers that fuse with the word (Tamil 500 = ஐந்நூறு): count -> (alone, more after).
    fused: Mapping[int, tuple[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class NumberTable:
    """Everything `verbalize_numbers` needs to speak numbers in one language."""

    below_100: tuple[str, ...]  # cardinals 0..99, standalone
    hundred: Scale
    thousand: Scale
    lakh: Scale
    crore: Scale
    one_before_noun: str  # "1 day" -> ఒక / एक
    one_in_compound_before_noun: str  # "21 days", "21 thousand" -> ఇరవై ఒక్క
    # Latin words after a number that make it attributive / oblique (lowercase).
    nouns: frozenset[str]
    postpositions: frozenset[str]
    # Ordinals: whole-word exceptions, then (suffix, replacement) on the last word.
    ordinal_exceptions: Mapping[int, str]
    ordinal_rules: tuple[tuple[str, str], ...]
    date_days_are_ordinal: bool  # Telugu "18th" -> 18th-day ordinal; Hindi says the cardinal
    date_word: str  # added after a bare date ordinal: तारीख / తేదీ
    rupee: str
    rupees: str
    rupees_joined: str  # before paise or a noun (Telugu oblique)
    paisa: str
    paise: str
    percent: str
    point: str
    plus: str
    am: str
    pm: str
    to: str  # ranges: "2-3" -> "two to three"
    o_clock: str  # "10:00" -> ten o'clock
    hours_joined: str  # "10:30" -> ten <hours_joined> thirty <minutes>
    minutes: str
    # A date day as cardinal + suffix on the last word (Tamil 18th = பதினெட்டாம்); overrides
    # `date_days_are_ordinal` when set.
    date_day_rules: tuple[tuple[str, str], ...] = ()


# Hindi 0-99, written out whole: the units fuse with the tens irregularly.
_HI_BELOW_100 = _split(
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ "
    "दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानबे बानबे तिरानबे चौरानबे पचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे"
)

# Telugu 0-19 and the tens; 21-99 are "<tens> <unit>" (ఇరవై ఒకటి, తొంభై తొమ్మిది).
_TE_BELOW_20 = _split(
    "సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది "
    "పది పదకొండు పన్నెండు పదమూడు పద్నాలుగు పదిహేను పదహారు పదిహేడు పద్దెనిమిది పందొమ్మిది"
)
_TE_TENS = _split("ఇరవై ముప్పై నలభై యాభై అరవై డెబ్బై ఎనభై తొంభై")  # 20, 30, ..., 90
_TE_BELOW_100 = (
    *_TE_BELOW_20,
    *(
        _TE_TENS[tens - 2] + ("" if unit == 0 else f" {_TE_BELOW_20[unit]}")
        for tens in range(2, 10)
        for unit in range(10)
    ),
)

# Words after a Telugu number that make it attributive (nouns) or oblique (both lists).
_TE_NOUNS = frozenset(
    _split("""
    emi emis installment installments roju rojulu rojula rojullo rojulo rojuki nela nelalu nelallo
    nelalo varam vaaram varalu vaaralu ganta gantalu gantallo gantalo nimishalu nimishallo
    saari sari sarlu saarlu day days working business week weeks month months year years
    hour hours minute minutes payment payments call calls time times late fee fees charge
    charges bounce penalty interest percent
    """)
)
# Tamil 0-19 and the tens' combining forms; 21-99 are "<combining> <unit>" (இருபத்து ஐந்து).
_TA_BELOW_20 = _split(
    "பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது "
    "பத்து பதினொன்று பன்னிரண்டு பதின்மூன்று பதினான்கு பதினைந்து பதினாறு பதினேழு பதினெட்டு "
    "பத்தொன்பது"
)
_TA_TENS = _split("இருபது முப்பது நாற்பது ஐம்பது அறுபது எழுபது எண்பது தொண்ணூறு")
_TA_TENS_JOINED = _split("இருபத்து முப்பத்து நாற்பத்து ஐம்பத்து அறுபத்து எழுபத்து எண்பத்து தொண்ணூற்று")
_TA_BELOW_100 = (
    *_TA_BELOW_20,
    *(
        _TA_TENS[tens - 2] if unit == 0 else f"{_TA_TENS_JOINED[tens - 2]} {_TA_BELOW_20[unit]}"
        for tens in range(2, 10)
        for unit in range(10)
    ),
)
# 200-900: fused, and their combining forms (இருநூற்று ஐம்பது).
_TA_HUNDREDS = dict(
    enumerate(
        zip(
            _split("இருநூறு முந்நூறு நானூறு ஐந்நூறு அறுநூறு எழுநூறு எண்ணூறு தொள்ளாயிரம்"),
            _split("இருநூற்று முந்நூற்று நானூற்று ஐந்நூற்று அறுநூற்று எழுநூற்று எண்ணூற்று தொள்ளாயிரத்து"),
            strict=True,
        ),
        start=2,
    )
)
_TA_THOUSAND_FUSED = {"ஒன்று": "ஓராயிரம்", "பதினொன்று": "பதினோராயிரம்"}


def _ta_thousands() -> dict[int, tuple[str, str]]:
    """2,000-99,000: the multiplier's last word fuses with ஆயிரம் (இரண்டு -> இரண்டாயிரம்)."""
    out: dict[int, tuple[str, str]] = {}
    for count in range(2, 100):
        *head, last = _TA_BELOW_100[count].split(" ")
        fused = _TA_THOUSAND_FUSED.get(last) or last.removesuffix("ு") + "ாயிரம்"
        alone = " ".join([*head, fused])
        out[count] = (alone, alone.removesuffix("ம்") + "த்து")
    return out


_TA_NOUNS = frozenset(
    _split("""
    emi emis installment installments naal naatkal maasam maasa maadham maadhangal vaaram
    vaarangal mani manineram neram thadavai murai day days working business week weeks month
    months year years hour hours minute minutes payment payments call calls time times late
    fee fees charge charges bounce penalty interest percent order orders item items attempt
    attempts parcel parcels
    """)
)
# Ordinals: ஐந்து -> ஐந்தாவது, நூறு -> நூறாவது, ஆயிரம் -> ஆயிரமாவது, கோடி -> கோடியாவது.
_TA_ORDINAL_RULES = (("ு", "ாவது"), ("ம்", "மாவது"), ("ி", "ியாவது"), ("", "ஆவது"))
_TA_DATE_RULES = (("ு", "ாம்"), ("ம்", "மாம்"), ("ி", "ியாம்"), ("", "ஆம்"))

_TE_POSTPOSITIONS = frozenset(
    _split("varaku meeda mida lopu lopala nunchi nundi daaka kanna tho kosam ki ku lo ni")
)

TABLES: dict[Lang, NumberTable] = {
    Lang.HI_EN: NumberTable(
        below_100=_HI_BELOW_100,
        hundred=Scale(100, "एक सौ", "एक सौ", "एक सौ", "सौ", "सौ"),
        thousand=Scale(1000, "एक हज़ार", "एक हज़ार", "एक हज़ार", "हज़ार", "हज़ार"),
        lakh=Scale(10**5, "एक लाख", "एक लाख", "एक लाख", "लाख", "लाख"),
        crore=Scale(10**7, "एक करोड़", "एक करोड़", "एक करोड़", "करोड़", "करोड़"),
        one_before_noun="एक",
        one_in_compound_before_noun="एक",
        nouns=frozenset(_split("emi emis kisht installment installments din day days baar")),
        postpositions=frozenset(),
        # Before a noun (rare: "5th EMI"); feminine, since EMI, kisht and tareekh are.
        ordinal_exceptions={1: "पहली", 2: "दूसरी", 3: "तीसरी", 4: "चौथी", 6: "छठी"},
        ordinal_rules=(("", "वीं"),),
        date_days_are_ordinal=False,
        date_word="तारीख",
        rupee="रुपया",
        rupees="रुपये",
        rupees_joined="रुपये",
        paisa="पैसा",
        paise="पैसे",
        percent="परसेंट",
        point="पॉइंट",
        plus="प्लस",
        am="एएम",
        pm="पीएम",
        to="से",
        o_clock="बजे",
        hours_joined="बजकर",
        minutes="मिनट",
    ),
    Lang.TE_EN: NumberTable(
        below_100=_TE_BELOW_100,
        hundred=Scale(100, "వంద", "వంద", "నూట", "వందలు", "వందల"),
        thousand=Scale(1000, "వెయ్యి", "వెయ్యి", "వెయ్యి", "వేలు", "వేల"),
        lakh=Scale(10**5, "ఒక లక్ష", "ఒక లక్ష", "ఒక లక్ష", "లక్షలు", "లక్షల"),
        crore=Scale(10**7, "ఒక కోటి", "ఒక కోటి", "ఒక కోటి", "కోట్లు", "కోట్ల"),
        one_before_noun="ఒక",
        one_in_compound_before_noun="ఒక్క",
        nouns=_TE_NOUNS,
        postpositions=_TE_POSTPOSITIONS,
        ordinal_exceptions={},
        # ఐదు -> ఐదవ, పది -> పదవ, ఇరవై -> ఇరవయ్యవ, వంద -> వందవ
        ordinal_rules=(("ు", "వ"), ("ి", "వ"), ("ై", "య్యవ"), ("", "వ")),
        date_days_are_ordinal=True,
        date_word="తేదీ",
        rupee="రూపాయి",
        rupees="రూపాయలు",
        rupees_joined="రూపాయల",
        paisa="పైసా",
        paise="పైసలు",
        percent="పర్సెంట్",
        point="పాయింట్",
        plus="ప్లస్",
        am="ఏఎం",
        pm="పీఎం",
        to="నుంచి",
        o_clock="గంటలు",
        hours_joined="గంటల",
        minutes="నిమిషాలు",
    ),
    Lang.TA_EN: NumberTable(
        below_100=_TA_BELOW_100,
        hundred=Scale(100, "நூறு", "நூறு", "நூற்று", "நூறு", "நூற்று", "நூறு", fused=_TA_HUNDREDS),
        thousand=Scale(
            1000,
            "ஆயிரம்",
            "ஆயிரம்",
            "ஆயிரத்து",
            "ஆயிரம்",
            "ஆயிரத்து",
            "ஆயிரம்",
            fused=_ta_thousands(),
        ),
        lakh=Scale(10**5, "ஒரு லட்சம்", "ஒரு லட்சம்", "ஒரு லட்சத்து", "லட்சம்", "லட்சத்து", "லட்சம்"),
        crore=Scale(10**7, "ஒரு கோடி", "ஒரு கோடி", "ஒரு கோடியே", "கோடி", "கோடியே", "கோடி"),
        one_before_noun="ஒரு",
        one_in_compound_before_noun="ஒரு",
        nouns=_TA_NOUNS,
        postpositions=frozenset(),
        ordinal_exceptions={1: "முதல்"},
        ordinal_rules=_TA_ORDINAL_RULES,
        date_days_are_ordinal=False,
        date_word="தேதி",
        rupee="ரூபாய்",
        rupees="ரூபாய்",
        rupees_joined="ரூபாய்",
        paisa="பைசா",
        paise="பைசா",
        percent="பர்சென்ட்",
        point="பாயிண்ட்",
        plus="பிளஸ்",
        am="ஏஎம்",
        pm="பிஎம்",
        to="முதல்",
        o_clock="மணி",
        hours_joined="மணி",
        minutes="நிமிடம்",
        date_day_rules=_TA_DATE_RULES,
    ),
}

# What follows the number: nothing special, a noun (attributive), or a postposition (oblique).
_ALONE, _NOUN, _POST = "alone", "noun", "post"


def cardinal(n: int, table: NumberTable, before: str = _ALONE) -> str:
    """`n` (>= 0) in words; `before` is what follows it (_ALONE, _NOUN or _POST)."""
    if n < 0:
        raise ValueError(f"negative number {n}")
    groups: list[tuple[int, Scale]] = []
    rest = n
    for scale in (table.crore, table.lakh, table.thousand, table.hundred):
        count, rest = divmod(rest, scale.value)
        groups.append((count, scale))
    words: list[str] = []
    for i, (count, scale) in enumerate(groups):
        if not count:
            continue
        more = rest > 0 or any(c for c, _ in groups[i + 1 :])
        if count == 1:
            if more:
                words.append(scale.one_before_more)
            else:
                words.append(scale.one_before_noun if before != _ALONE else scale.one)
        elif count in scale.fused:
            alone, joined_form = scale.fused[count]
            words.append(joined_form if more else alone)
        else:
            multiplier = cardinal(count, table, _NOUN)
            if more:
                word = scale.many_joined
            elif before != _ALONE:
                word = scale.many_before_noun or scale.many_joined
            else:
                word = scale.many
            words.append(f"{multiplier} {word}")
    if rest or not words:
        words.append(_below_100(rest, table, before, alone=not words))
    return " ".join(words)


def _below_100(n: int, table: NumberTable, before: str, *, alone: bool) -> str:
    word = table.below_100[n]
    one = table.below_100[1]
    if before == _NOUN and (word == one or word.endswith(f" {one}")):
        attributive = table.one_before_noun if word == one and alone else None
        attributive = attributive or table.one_in_compound_before_noun
        return word[: len(word) - len(one)] + attributive
    return word


def _apply_suffix_rules(word: str, rules: tuple[tuple[str, str], ...]) -> str:
    for suffix, replacement in rules:
        if word.endswith(suffix):
            return word[: len(word) - len(suffix)] + replacement
    return word


def ordinal(n: int, table: NumberTable) -> str:
    """The ordinal adjective of `n` ("5th" -> ఐదవ / पाँचवीं)."""
    if n in table.ordinal_exceptions:
        return table.ordinal_exceptions[n]
    words = cardinal(n, table).split(" ")
    words[-1] = _apply_suffix_rules(words[-1], table.ordinal_rules)
    return " ".join(words)


def date_day(n: int, table: NumberTable) -> str:
    """The day of a date ("18th" alone or before a month): ordinal, cardinal or suffixed."""
    if table.date_day_rules:
        words = cardinal(n, table).split(" ")
        words[-1] = _apply_suffix_rules(words[-1], table.date_day_rules)
        return " ".join(words)
    return ordinal(n, table) if table.date_days_are_ordinal else cardinal(n, table)


def digits(text: str, table: NumberTable) -> str:
    """Every digit of `text` read one by one; other characters dropped ("98-76" -> 4 words)."""
    return " ".join(table.below_100[int(d)] for d in text if d.isdigit())


def _decimal(int_part: int, fraction: str, table: NumberTable, before: str) -> str:
    if not fraction:
        return cardinal(int_part, table, before)
    return f"{cardinal(int_part, table)} {table.point} {digits(fraction, table)}"


# --- the passes ------------------------------------------------------------------------

_MONTHS = _split(
    "January February March April May June July August September October November December"
)
_MONTH_WORDS = frozenset({"sept"} | {w.lower() for m in _MONTHS for w in (m, m[:3])})
_DATE_WORDS = frozenset(
    _split(
        "date tareekh tarikh taarikh tareek tarik tedi tedee tariku tareeku taareeku "
        "thedhi thethi theti thedi"
    )
)
_ID_WORDS = frozenset(
    _split("number no num ref reference id otp pin code digits ending a/c utr txn")
)
_ID_LINKS = frozenset(_split("hai is ka ki ke"))
_ENGLISH_FUNCTION_WORDS = frozenset(
    _split("""
    the a an is are was were be been am i you your we our us it its this that these those
    of to in on at for from with by and or but if will would can could should please has
    have had do does did not my me he she they them their there here what when which who
    """)
)

_NUM = r"\d{1,3}(?:,\d{3})+|\d{1,3}(?:,\d{2})*,\d{3}|\d+"  # Western, Indian, plain
_START = r"(?<![\w#@/])(?<!\d[.:])"  # not inside a word, an id, or another number
_END = r"(?![A-Za-z\d])"
_SCALE_WORD = r"(lakhs?|lacs?|crores?|cr)\b"
_RUPEE_WORDS = r"(?:rupees?|rupaye|rupaiye|rupaiya|rupaya|rupay|rupayalu|rupaayalu|rs\b\.?)"

_SLASH_DATE = re.compile(rf"{_START}(\d{{1,2}})([/-])(\d{{1,2}})\2(\d{{4}}|\d{{2}}){_END}")
_MASKED = re.compile(rf"{_START}(\d{{2,5}})(?=-[Xx]{{3,}})")
_PHONE = re.compile(rf"{_START}(\+?\d{{2,5}}(?:[ -]\d{{2,5}}){{1,4}}){_END}")
_LONG = re.compile(rf"{_START}\d{{7,}}{_END}")
_CURRENCY_PREFIX = re.compile(
    rf"(?:₹|\b(?:rs|inr)\.?(?=\s*\d))\s*({_NUM})(\.\d+)?(?:\s*{_SCALE_WORD})?(?:\s*/-)?"
    rf"(?:\s*{_RUPEE_WORDS}(?![A-Za-z]))?",
    re.IGNORECASE,
)
_CURRENCY_SUFFIX = re.compile(
    rf"{_START}({_NUM})(\.\d+)?(?:\s*{_SCALE_WORD})?(?:\s*/-|\s*{_RUPEE_WORDS}(?![A-Za-z]))",
    re.IGNORECASE,
)
_SCALED = re.compile(rf"{_START}({_NUM})(\.\d+)?\s*{_SCALE_WORD}", re.IGNORECASE)
_CLOCK = re.compile(
    rf"{_START}(\d{{1,2}})(?::(\d{{2}}))?\s*(am|pm|a\.m\.|p\.m\.)(?![A-Za-z])", re.IGNORECASE
)
_COLON_TIME = re.compile(rf"{_START}(\d{{1,2}}):(\d{{2}}){_END}")
_PERCENT = re.compile(rf"{_START}({_NUM})(\.\d+)?\s*%")
_ORDINAL = re.compile(rf"{_START}(\d{{1,2}})(?:st|nd|rd|th)\b", re.IGNORECASE)
_TE_ORDINAL = re.compile(rf"{_START}(\d{{1,3}})vaa?\b")
_RANGE = re.compile(rf"{_START}(\d{{1,3}})\s?-\s?(\d{{1,3}}){_END}")
_HYPHEN_UNIT = re.compile(rf"{_START}(\d+)-(?=[A-Za-z])")
_NUMBER = re.compile(rf"{_START}({_NUM})(\.\d+)?{_END}")

_SENTENCE = re.compile(r"(?<=[.!?])(?<![Rr][Ss]\.)(?<!\b[Nn][Oo]\.)(\s+)")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_INDIC_SCRIPT = re.compile(r"[ऀ-ॿ஀-௿ఀ-౿]")
_NEXT_WORD = re.compile(r"\s+([A-Za-z][A-Za-z.]*)")
_PUNCT = ".,:;!?\"'()"
_PREV_WORDS = re.compile(r"(\S+)\s+(\S+)\s*$|(\S+)\s*$")


def _next_word(text: str, end: int) -> str:
    m = _NEXT_WORD.match(text, end)
    return m.group(1).lower().rstrip(".") if m else ""


def _prev_words(text: str, start: int) -> tuple[str, str]:
    """The word before position `start` and the one before that (lowercase, may be '')."""
    m = _PREV_WORDS.search(text[:start])
    if m is None:
        return "", ""
    if m.group(3) is not None:
        return _bare(m.group(3)), ""
    return _bare(m.group(2)), _bare(m.group(1))


def _bare(word: str) -> str:
    return word.lower().strip(_PUNCT) or word


def _before(table: NumberTable, text: str, end: int) -> str:
    word = _next_word(text, end)
    if word in table.nouns:
        return _NOUN
    if word in table.postpositions:
        return _POST
    return _ALONE


def _int(num: str) -> int:
    return int(num.replace(",", ""))


def _scaled_value(num: str, fraction: str | None, scale_word: str | None) -> tuple[int, str]:
    """('1', '.5', 'lakh') -> (150000, ''); without a scale word the fraction is kept."""
    if not scale_word:
        return _int(num), (fraction or "")[1:]
    multiplier = 10**7 if scale_word.lower().startswith("cr") else 10**5
    whole = _int(num) * multiplier
    if fraction:
        whole += int(fraction[1:]) * multiplier // 10 ** (len(fraction) - 1)
    return whole, ""


def _amount(rupees: int, fraction: str, table: NumberTable, before: str) -> str:
    paise = int((fraction + "00")[:2]) if 0 < len(fraction) <= 2 else 0
    if len(fraction) > 2:  # not money-shaped: read the decimal, then the currency
        return f"{_decimal(rupees, fraction, table, _NOUN)} {table.rupees}"
    parts: list[str] = []
    if rupees or not paise:
        joined = paise > 0 or before != _ALONE
        word = table.rupee if rupees == 1 else (table.rupees_joined if joined else table.rupees)
        parts.append(f"{cardinal(rupees, table, _NOUN)} {word}")
    if paise:
        parts.append(
            f"{cardinal(paise, table, _NOUN)} {table.paisa if paise == 1 else table.paise}"
        )
    return " ".join(parts)


def _verbalize_sentence(text: str, table: NumberTable) -> str:
    t = table

    def sub(pattern: re.Pattern[str], fn: Callable[[re.Match[str]], str]) -> None:
        nonlocal text
        text = pattern.sub(fn, text)

    def slash_date(m: re.Match[str]) -> str:
        day, month, year = int(m.group(1)), int(m.group(3)), m.group(4)
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return digits(m.group(0), t)
        full_year = int(year) + (2000 if len(year) == 2 else 0)
        return f"{cardinal(day, t)} {_MONTHS[month - 1]} {cardinal(full_year, t)}"

    def phone(m: re.Match[str]) -> str:
        raw = m.group(1)
        groups = re.split(r"[ -]", raw.lstrip("+"))
        local = groups[1:] if raw.startswith("+") else groups  # "+91" is a country code
        if sum(len(g) for g in groups) < 7 or ("-" not in raw and min(map(len, local)) < 3):
            return m.group(0)  # not phone-shaped: ranges, "2 3 din", amounts
        plus = f"{t.plus} " if raw.startswith("+") else ""
        return plus + ", ".join(digits(g, t) for g in groups)

    def currency(m: re.Match[str]) -> str:
        rupees, fraction = _scaled_value(m.group(1), m.group(2), m.group(3))
        return _amount(rupees, fraction, t, _before(t, text, m.end()))

    def scaled(m: re.Match[str]) -> str:
        value, _ = _scaled_value(m.group(1), m.group(2), m.group(3))
        return cardinal(value, t, _before(t, text, m.end()))

    def clock(m: re.Match[str]) -> str:
        marker = t.pm if m.group(3).lower().startswith("p") else t.am
        hours = cardinal(int(m.group(1)), t)
        minutes = int(m.group(2) or 0)
        spoken = f"{hours} {cardinal(minutes, t)}" if minutes else hours
        return f"{spoken} {marker}"

    def colon_time(m: re.Match[str]) -> str:
        hours, minutes = int(m.group(1)), int(m.group(2))
        if hours > 23 or minutes > 59:
            return m.group(0)
        if not minutes:
            return f"{cardinal(hours, t)} {t.o_clock}"
        return f"{cardinal(hours, t)} {t.hours_joined} {cardinal(minutes, t)} {t.minutes}"

    def percent(m: re.Match[str]) -> str:
        return f"{_decimal(_int(m.group(1)), (m.group(2) or '')[1:], t, _NOUN)} {t.percent}"

    def date_ordinal(m: re.Match[str]) -> str:
        n = int(m.group(1))
        nxt = _next_word(text, m.end())
        prev, _ = _prev_words(text, m.start())
        if nxt in t.nouns:  # "5th EMI": an ordinal adjective, not a date
            return ordinal(n, t)
        day = date_day(n, t)
        if nxt in _MONTH_WORDS or nxt in _DATE_WORDS or prev in _DATE_WORDS:
            return day
        return f"{day} {t.date_word}"

    def te_ordinal(m: re.Match[str]) -> str:
        return ordinal(int(m.group(1)), t)

    def number_range(m: re.Match[str]) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        return f"{cardinal(a, t)} {t.to} {cardinal(b, t, _before(t, text, m.end()))}"

    def hyphen_unit(m: re.Match[str]) -> str:
        return f"{cardinal(int(m.group(1)), t, _NOUN)} "

    def number(m: re.Match[str]) -> str:
        num, fraction = m.group(1), (m.group(2) or "")[1:]
        prev, prev2 = _prev_words(text, m.start())
        plain = num.isdigit()
        if (
            plain
            and len(num) >= 3
            and (prev in _ID_WORDS or (prev in _ID_LINKS and prev2 in _ID_WORDS))
        ):
            return digits(num, t) + (f" {t.point} {digits(fraction, t)}" if fraction else "")
        if plain and len(num) >= 3 and num.startswith("0"):
            return digits(num, t)
        return _decimal(_int(num), fraction, t, _before(t, text, m.end()))

    sub(_SLASH_DATE, slash_date)
    sub(_MASKED, lambda m: digits(m.group(1), t))
    sub(_LONG, lambda m: digits(m.group(0), t))
    sub(_PHONE, phone)
    sub(_CURRENCY_PREFIX, currency)
    sub(_CURRENCY_SUFFIX, currency)
    sub(_SCALED, scaled)
    sub(_CLOCK, clock)
    sub(_COLON_TIME, colon_time)
    sub(_PERCENT, percent)
    sub(_ORDINAL, date_ordinal)
    sub(_TE_ORDINAL, te_ordinal)
    sub(_RANGE, number_range)
    sub(_HYPHEN_UNIT, hyphen_unit)
    sub(_NUMBER, number)
    return text


def is_plain_english(sentence: str, lang: Lang) -> bool:
    """True for a sentence an Indic reply switched fully into English: digits stay digits."""
    if _INDIC_SCRIPT.search(sentence):
        return False
    words = _LATIN_WORD.findall(sentence)
    if len(words) < 3 or any(is_romanized_indic(w, lang) for w in words):
        return False
    return any(w.lower() in _ENGLISH_FUNCTION_WORDS for w in words)


def verbalize_numbers(text: str, lang: Lang | None) -> str:
    """`text` with its numbers spelled out in `lang`'s words and script (module doc).

    Without a language (`None`) or for a language without a table the text is unchanged;
    plainly English sentences keep their digits.
    """
    if lang is None or lang not in TABLES or not re.search(r"\d|[०-९௦-௯౦-౯]", text):
        return text
    table = TABLES[lang]
    parts = _SENTENCE.split(native_digits_to_ascii(text))
    out: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 or not re.search(r"\d", part) or is_plain_english(part, lang):
            out.append(part)
        else:
            out.append(_verbalize_sentence(part, table))
    return "".join(out)
