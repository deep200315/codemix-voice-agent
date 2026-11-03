import re

import pytest

from codemix.domain.enums import Lang
from codemix.text.verbalize import TABLES, cardinal, ordinal, verbalize_numbers

HI, TE = Lang.HI_EN, Lang.TE_EN
_ASCII_DIGIT = re.compile(r"[0-9]")

# Written out a second time, independently of the module's table, one decade per row.
_HINDI_ROWS = """
शून्य एक दो तीन चार पाँच छह सात आठ नौ
दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस
बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस
तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस
चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास
पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ
साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर
सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी
अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी
नब्बे इक्यानबे बानबे तिरानबे चौरानबे पचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे
"""
_TELUGU_ROWS = """
సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది
పది పదకొండు పన్నెండు పదమూడు పద్నాలుగు పదిహేను పదహారు పదిహేడు పద్దెనిమిది పందొమ్మిది
"""
_TELUGU_TENS = "ఇరవై ముప్పై నలభై యాభై అరవై డెబ్బై ఎనభై తొంభై"
HINDI_0_99 = _HINDI_ROWS.split()
TELUGU_0_19 = _TELUGU_ROWS.split()
TELUGU_TENS = _TELUGU_TENS.split()


def _telugu_expected(n: int) -> str:
    if n < 20:
        return TELUGU_0_19[n]
    tens, unit = divmod(n, 10)
    return TELUGU_TENS[tens - 2] + (f" {TELUGU_0_19[unit]}" if unit else "")


EXPECTED_0_100 = {
    HI: [*HINDI_0_99, "एक सौ"],
    TE: [*(_telugu_expected(n) for n in range(100)), "వంద"],
}


@pytest.mark.parametrize("lang", [HI, TE])
def test_zero_to_hundred_against_the_tables(lang: Lang) -> None:
    expected = EXPECTED_0_100[lang]
    assert len(expected) == 101 and len(set(expected)) == 101
    for n in range(101):
        assert cardinal(n, TABLES[lang]) == expected[n], n
        assert verbalize_numbers(f"Total {n} hai.", lang) == f"Total {expected[n]} hai.", n


@pytest.mark.parametrize(
    ("n", "telugu", "hindi"),
    [
        (100, "వంద", "एक सौ"),
        (101, "నూట ఒకటి", "एक सौ एक"),
        (150, "నూట యాభై", "एक सौ पचास"),
        (350, "మూడు వందల యాభై", "तीन सौ पचास"),
        (500, "ఐదు వందలు", "पाँच सौ"),
        (1000, "వెయ్యి", "एक हज़ार"),
        (1100, "వెయ్యి వంద", "एक हज़ार एक सौ"),
        (1500, "వెయ్యి ఐదు వందలు", "एक हज़ार पाँच सौ"),
        (2000, "రెండు వేలు", "दो हज़ार"),
        (2500, "రెండు వేల ఐదు వందలు", "दो हज़ार पाँच सौ"),
        (4650, "నాలుగు వేల ఆరు వందల యాభై", "चार हज़ार छह सौ पचास"),
        (10500, "పది వేల ఐదు వందలు", "दस हज़ार पाँच सौ"),
        (21000, "ఇరవై ఒక్క వేలు", "इक्कीस हज़ार"),
        (100000, "ఒక లక్ష", "एक लाख"),
        (150000, "ఒక లక్ష యాభై వేలు", "एक लाख पचास हज़ार"),
        (2500000, "ఇరవై ఐదు లక్షలు", "पच्चीस लाख"),
        (10000000, "ఒక కోటి", "एक करोड़"),
        (
            23456789,
            "రెండు కోట్ల ముప్పై నాలుగు లక్షల యాభై ఆరు వేల ఏడు వందల ఎనభై తొమ్మిది",
            "दो करोड़ चौंतीस लाख छप्पन हज़ार सात सौ नवासी",
        ),
        (1500000000, "నూట యాభై కోట్లు", "एक सौ पचास करोड़"),
    ],
)
def test_indian_grouping_lakh_and_crore(n: int, telugu: str, hindi: str) -> None:
    assert cardinal(n, TABLES[TE]) == telugu
    assert cardinal(n, TABLES[HI]) == hindi


@pytest.mark.parametrize(
    ("raw", "telugu", "hindi"),
    [
        ("1,50,000", "ఒక లక్ష యాభై వేలు", "एक लाख पचास हज़ार"),
        ("150,000", "ఒక లక్ష యాభై వేలు", "एक लाख पचास हज़ार"),
        ("12,34,567", "పన్నెండు లక్షల ముప్పై నాలుగు వేల ఐదు వందల అరవై ఏడు", None),
        ("1.5 lakh", "ఒక లక్ష యాభై వేలు", "एक लाख पचास हज़ार"),
        ("2 crore", "రెండు కోట్లు", "दो करोड़"),
    ],
)
def test_grouped_and_scaled_numbers(raw: str, telugu: str, hindi: str | None) -> None:
    assert verbalize_numbers(f"Mottam {raw} andi.", TE) == f"Mottam {telugu} andi."
    if hindi:
        assert verbalize_numbers(f"Kul {raw} hai.", HI) == f"Kul {hindi} hai."


def test_telugu_scale_words_take_the_oblique_form_before_a_noun() -> None:
    assert verbalize_numbers("₹2,500", TE) == "రెండు వేల ఐదు వందల రూపాయలు"
    assert verbalize_numbers("₹2,500", HI) == "दो हज़ार पाँच सौ रुपये"
    assert verbalize_numbers("Mee ₹4,800 EMI", TE) == "Mee నాలుగు వేల ఎనిమిది వందల రూపాయల EMI"
    assert verbalize_numbers("cap 500 varaku", TE) == "cap ఐదు వందల varaku"
    assert verbalize_numbers("2000 ippudu", TE) == "రెండు వేలు ippudu"  # an adverb: no change


def test_one_before_a_noun() -> None:
    assert verbalize_numbers("1 working day lo", TE) == "ఒక working day lo"
    assert verbalize_numbers("21 rojulu", TE) == "ఇరవై ఒక్క rojulu"
    assert verbalize_numbers("1 ki", TE) == "ఒకటి ki"  # a postposition keeps the number form
    assert verbalize_numbers("1 din", HI) == "एक din"


@pytest.mark.parametrize(
    ("raw", "telugu", "hindi"),
    [
        ("₹500", "ఐదు వందల రూపాయలు", "पाँच सौ रुपये"),
        ("Rs. 15000", "పదిహేను వేల రూపాయలు", "पंद्रह हज़ार रुपये"),
        ("rs500", "ఐదు వందల రూపాయలు", "पाँच सौ रुपये"),
        ("INR 1,50,000", "ఒక లక్ష యాభై వేల రూపాయలు", "एक लाख पचास हज़ार रुपये"),
        ("2500 rupees", "రెండు వేల ఐదు వందల రూపాయలు", "दो हज़ार पाँच सौ रुपये"),
        ("500 rupaye", "ఐదు వందల రూపాయలు", "पाँच सौ रुपये"),
        ("500/-", "ఐదు వందల రూపాయలు", "पाँच सौ रुपये"),
        ("₹1", "ఒక రూపాయి", "एक रुपया"),
        ("₹2,500.50", "రెండు వేల ఐదు వందల రూపాయల యాభై పైసలు", "दो हज़ार पाँच सौ रुपये पचास पैसे"),
        ("₹99.5", "తొంభై తొమ్మిది రూపాయల యాభై పైసలు", "निन्यानबे रुपये पचास पैसे"),
        ("₹0.75", "డెబ్బై ఐదు పైసలు", "पचहत्तर पैसे"),
        ("₹1.5 lakh", "ఒక లక్ష యాభై వేల రూపాయలు", "एक लाख पचास हज़ार रुपये"),
    ],
)
def test_amounts(raw: str, telugu: str, hindi: str) -> None:
    assert verbalize_numbers(raw, TE) == telugu
    assert verbalize_numbers(raw, HI) == hindi


@pytest.mark.parametrize(
    ("raw", "telugu", "hindi"),
    [
        ("18th ki", "పద్దెనిమిదవ తేదీ ki", "अठारह तारीख ki"),
        ("5th", "ఐదవ తేదీ", "पाँच तारीख"),
        ("1st", "ఒకటవ తేదీ", "एक तारीख"),
        ("2nd ki", "రెండవ తేదీ ki", "दो तारीख ki"),
        ("20th", "ఇరవయ్యవ తేదీ", "बीस तारीख"),
        ("23rd", "ఇరవై మూడవ తేదీ", "तेईस तारीख"),
        ("5th November", "ఐదవ November", "पाँच November"),
        ("5 November", "ఐదు November", "पाँच November"),
        ("due date 18th", "due date పద్దెనిమిదవ", "due date अठारह"),
        ("12 tareekh", "పన్నెండు tareekh", "बारह tareekh"),
        ("12/11/2026", "పన్నెండు November రెండు వేల ఇరవై ఆరు", "बारह November दो हज़ार छब्बीस"),
        ("05-01-26", "ఐదు January రెండు వేల ఇరవై ఆరు", "पाँच January दो हज़ार छब्बीस"),
        ("4va roju", "నాలుగవ roju", "चौथी roju"),
        ("5th EMI", "ఐదవ EMI", "पाँचवीं EMI"),
    ],
)
def test_dates_and_ordinals(raw: str, telugu: str, hindi: str) -> None:
    assert verbalize_numbers(raw, TE) == telugu
    assert verbalize_numbers(raw, HI) == hindi


def test_telugu_ordinals_of_every_day_of_the_month() -> None:
    for day in range(1, 32):
        word = ordinal(day, TABLES[TE])
        assert word.endswith("వ") and not _ASCII_DIGIT.search(word), day
    assert ordinal(30, TABLES[TE]) == "ముప్పయ్యవ"
    assert ordinal(31, TABLES[TE]) == "ముప్పై ఒకటవ"


@pytest.mark.parametrize(
    ("raw", "telugu", "hindi"),
    [
        ("2%", "రెండు పర్సెంట్", "दो परसेंट"),
        ("2 percent", "రెండు percent", "दो percent"),
        ("0.2%", "సున్నా పాయింట్ రెండు పర్సెంట్", "शून्य पॉइंट दो परसेंट"),
        ("100%", "వంద పర్సెంట్", "एक सौ परसेंट"),
        ("2.5 ghante", "రెండు పాయింట్ ఐదు ghante", "दो पॉइंट पाँच ghante"),
    ],
)
def test_percentages_and_decimals(raw: str, telugu: str, hindi: str) -> None:
    assert verbalize_numbers(raw, TE) == telugu
    assert verbalize_numbers(raw, HI) == hindi


@pytest.mark.parametrize(
    ("raw", "telugu", "hindi"),
    [
        ("8 baje", "ఎనిమిది baje", "आठ baje"),
        ("8 am", "ఎనిమిది ఏఎం", "आठ एएम"),
        ("7pm", "ఏడు పీఎం", "सात पीएम"),
        ("7 p.m.", "ఏడు పీఎం", "सात पीएम"),
        ("10:30", "పది గంటల ముప్పై నిమిషాలు", "दस बजकर तीस मिनट"),
        ("10:00", "పది గంటలు", "दस बजे"),
        ("10:30 am", "పది ముప్పై ఏఎం", "दस तीस एएम"),
    ],
)
def test_times(raw: str, telugu: str, hindi: str) -> None:
    assert verbalize_numbers(raw, TE) == telugu
    assert verbalize_numbers(raw, HI) == hindi


@pytest.mark.parametrize(
    ("raw", "telugu", "hindi"),
    [
        ("2-3 din", "రెండు నుంచి మూడు din", "दो से तीन din"),
        ("3-day grace", "మూడు day grace", "तीन day grace"),
        ("12-month", "పన్నెండు month", "बारह month"),
    ],
)
def test_ranges_and_hyphenated_units(raw: str, telugu: str, hindi: str) -> None:
    assert verbalize_numbers(raw, TE) == telugu
    assert verbalize_numbers(raw, HI) == hindi


@pytest.mark.parametrize(
    ("raw", "telugu", "hindi"),
    [
        (
            "1800-123-4567",
            "ఒకటి ఎనిమిది సున్నా సున్నా, ఒకటి రెండు మూడు, నాలుగు ఐదు ఆరు ఏడు",
            "एक आठ शून्य शून्य, एक दो तीन, चार पाँच छह सात",
        ),
        (
            "9876543210",
            "తొమ్మిది ఎనిమిది ఏడు ఆరు ఐదు నాలుగు మూడు రెండు ఒకటి సున్నా",
            "नौ आठ सात छह पाँच चार तीन दो एक शून्य",
        ),
        (
            "+91 98765 43210",
            "ప్లస్ తొమ్మిది ఒకటి, తొమ్మిది ఎనిమిది ఏడు ఆరు ఐదు, నాలుగు మూడు రెండు ఒకటి సున్నా",
            "प्लस नौ एक, नौ आठ सात छह पाँच, चार तीन दो एक शून्य",
        ),
        ("1800-XXX-XXXX", "ఒకటి ఎనిమిది సున్నా సున్నా-XXX-XXXX", "एक आठ शून्य शून्य-XXX-XXXX"),
        ("number 9876", "number తొమ్మిది ఎనిమిది ఏడు ఆరు", "number नौ आठ सात छह"),
        ("account number hai 5200", None, "account number hai पाँच दो शून्य शून्य"),
        ("reference 007", "reference సున్నా సున్నా ఏడు", "reference शून्य शून्य सात"),
    ],
)
def test_identifiers_are_read_digit_by_digit(raw: str, telugu: str | None, hindi: str) -> None:
    if telugu:
        assert verbalize_numbers(raw, TE) == telugu
    assert verbalize_numbers(raw, HI) == hindi


# Real reply sentences from the agent's data (data/synth, results/*/raw).
REAL_SENTENCES = [
    (
        HI,
        "Aapki ₹4,650 ki EMI 6 tarikh ko due thi, aaj 10 hai.",
        "Aapki चार हज़ार छह सौ पचास रुपये ki EMI छह tarikh ko due thi, aaj दस hai.",
    ),
    (
        HI,
        "₹6,400 ka 2 percent, yaani ₹128.",
        "छह हज़ार चार सौ रुपये ka दो percent, yaani एक सौ अट्ठाईस रुपये.",
    ),
    (
        HI,
        "Agar 18th tak payment ho gayi toh no late charge.",
        "Agar अठारह तारीख tak payment ho gayi toh no late charge.",
    ),
    (
        HI,
        "Calls sirf 8 baje subah se 7 baje shaam ke beech hote hain.",
        "Calls sirf आठ baje subah se सात baje shaam ke beech hote hain.",
    ),
    (
        HI,
        "Loan band karne ke baad 7 working days mein NOC bhi mil jata hai.",
        "Loan band karne ke baad सात working days mein NOC bhi mil jata hai.",
    ),
    (
        HI,
        "Koi foreclosure charge nahi, fixed rate par 2% of outstanding.",
        "Koi foreclosure charge nahi, fixed rate par दो परसेंट of outstanding.",
    ),
    (
        HI,
        "Aaj ₹3,000 UPI se kar do, 15 ko baki.",
        "Aaj तीन हज़ार रुपये UPI se kar do, पंद्रह ko baki.",
    ),
    (
        TE,
        "Mee ₹4,800 EMI ippudu varaku raaledu andi.",
        "Mee నాలుగు వేల ఎనిమిది వందల రూపాయల EMI ippudu varaku raaledu andi.",
    ),
    (
        TE,
        "Late fee overdue EMI meeda 2% per month, and oka EMI ki maximum ₹500.",
        "Late fee overdue EMI meeda రెండు పర్సెంట్ per month, and oka EMI ki maximum ఐదు వందల రూపాయలు.",
    ),
    (
        TE,
        "17th lopu kattesthe late fee ledu andi, interest matram normal.",
        "పదిహేడవ తేదీ lopu kattesthe late fee ledu andi, interest matram normal.",
    ),
    (
        TE,
        "2,000 ippudu app lo kattandi, 15th ki 3,000 ani note chesanu.",
        "రెండు వేలు ippudu app lo kattandi, పదిహేనవ తేదీ ki మూడు వేలు ani note chesanu.",
    ),
    (
        TE,
        "Breakup cheptanu: gata nela auto-debit fail ayindi, anduke bounce charge 350.",
        "Breakup cheptanu: gata nela auto-debit fail ayindi, anduke bounce charge మూడు వందల యాభై.",
    ),
    (
        TE,
        "Due date mundu EMI date 14 rojulu varaku extend cheyochu.",
        "Due date mundu EMI date పద్నాలుగు rojulu varaku extend cheyochu.",
    ),
    (TE, "Avunu andi, 4va roju nunchi fee undi.", "Avunu andi, నాలుగవ roju nunchi fee undi."),
    (
        TE,
        "Late fee 2% nelaki, cap 500 varaku ne andi.",
        "Late fee రెండు పర్సెంట్ nelaki, cap ఐదు వందల varaku ne andi.",
    ),
    (
        TE,
        "Ravi garu, I hear you, and 3,000 now is genuinely helpful.",
        "Ravi garu, I hear you, and మూడు వేలు now is genuinely helpful.",
    ),
]


@pytest.mark.parametrize(("lang", "raw", "expected"), REAL_SENTENCES)
def test_real_reply_sentences(lang: Lang, raw: str, expected: str) -> None:
    assert verbalize_numbers(raw, lang) == expected


@pytest.mark.parametrize(
    "english",
    [
        "Late fee is 2 percent per month only on the overdue EMI.",
        "Your EMI of ₹2,500 is due on the 5th.",
        "You can call us at 1800-123-4567.",
    ],
)
def test_plain_english_sentences_keep_their_digits(english: str) -> None:
    assert verbalize_numbers(english, TE) == english
    mixed = f"Mee EMI 5th ki due andi. {english}"
    assert verbalize_numbers(mixed, TE) == f"Mee EMI ఐదవ తేదీ ki due andi. {english}"


def test_no_language_keeps_digits() -> None:
    assert verbalize_numbers("₹2,500 on the 5th", None) == "₹2,500 on the 5th"


@pytest.mark.parametrize(
    "text",
    [
        "Meeru oka date cheppandi. Salary delay ki ee problem undi!",
        "Aap kab tak payment kar payenge?",
        "",
        "మీరు పేమెంట్ చేయండి.",
    ],
)
@pytest.mark.parametrize("lang", [HI, TE])
def test_text_without_digits_is_unchanged(text: str, lang: Lang) -> None:
    assert verbalize_numbers(text, lang) == text


def test_alphanumeric_tokens_and_citations_are_left_alone() -> None:
    text = "PAN ABCDE1234F, payment_methods#2, 4G"
    assert verbalize_numbers(text, TE) == text


def test_native_digits_are_read_too() -> None:
    assert verbalize_numbers("₹౨,౫౦౦ కట్టండి", TE) == "రెండు వేల ఐదు వందల రూపాయలు కట్టండి"
    assert verbalize_numbers("५ तारीख", HI) == "पाँच तारीख"


@pytest.mark.parametrize("lang", [HI, TE])
@pytest.mark.parametrize(("_", "raw", "__"), REAL_SENTENCES)
def test_idempotent(lang: Lang, _: Lang, raw: str, __: str) -> None:
    once = verbalize_numbers(raw, lang)
    assert verbalize_numbers(once, lang) == once


@pytest.mark.parametrize(("lang", "raw", "_"), REAL_SENTENCES)
def test_no_ascii_digits_survive_in_indic_sentences(lang: Lang, raw: str, _: str) -> None:
    assert not _ASCII_DIGIT.search(verbalize_numbers(raw, lang))


TA = Lang.TA_EN


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "பூஜ்ஜியம்"),
        (11, "பதினொன்று"),
        (19, "பத்தொன்பது"),
        (21, "இருபத்து ஒன்று"),
        (99, "தொண்ணூற்று ஒன்பது"),
        (100, "நூறு"),
        (150, "நூற்று ஐம்பது"),
        (500, "ஐந்நூறு"),
        (999, "தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது"),
        (1000, "ஆயிரம்"),
        (1500, "ஆயிரத்து ஐந்நூறு"),
        (2000, "இரண்டாயிரம்"),
        (2500, "இரண்டாயிரத்து ஐந்நூறு"),
        (11000, "பதினோராயிரம்"),
        (21000, "இருபத்து ஓராயிரம்"),
        (100000, "ஒரு லட்சம்"),
        (150000, "ஒரு லட்சத்து ஐம்பதாயிரம்"),
        (2500000, "இருபத்து ஐந்து லட்சம்"),
        (15000000, "ஒரு கோடியே ஐம்பது லட்சம்"),
    ],
)
def test_tamil_cardinals_fuse_hundreds_and_thousands(n: int, words: str) -> None:
    assert cardinal(n, TABLES[TA]) == words


def test_tamil_ordinals_and_date_days() -> None:
    assert ordinal(1, TABLES[TA]) == "முதல்"
    assert ordinal(5, TABLES[TA]) == "ஐந்தாவது"
    assert verbalize_numbers("5th EMI", TA) == "ஐந்தாவது EMI"
    assert verbalize_numbers("18th ku kattunga", TA) == "பதினெட்டாம் தேதி ku kattunga"
    assert verbalize_numbers("21st November", TA) == "இருபத்து ஒன்றாம் November"


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("EMI ₹2,500 due", "EMI இரண்டாயிரத்து ஐந்நூறு ரூபாய் due"),
        ("₹2,500.50", "இரண்டாயிரத்து ஐந்நூறு ரூபாய் ஐம்பது பைசா"),
        ("1 naal la", "ஒரு naal la"),  # one before a noun is ஒரு
        ("10:30 ku call", "பத்து மணி முப்பது நிமிடம் ku call"),
        ("2-3 days aagum", "இரண்டு முதல் மூன்று days aagum"),
        ("2% interest", "இரண்டு பர்சென்ட் interest"),
        ("௫௦௦ ரூபாய்", "ஐந்நூறு ரூபாய்"),  # Tamil digits
        ("Your EMI of 4500 is due on the 5th.", "Your EMI of 4500 is due on the 5th."),
    ],
)
def test_tamil_replies_speak_numbers_in_tamil(text: str, spoken: str) -> None:
    assert verbalize_numbers(text, TA) == spoken
