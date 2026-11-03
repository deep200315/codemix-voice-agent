import itertools
import re
from typing import Any

import pytest

from codemix.components.tts.chunking import sentence_chunks
from codemix.components.tts.frontend import spoken_form
from codemix.components.tts.parler import ParlerTTS
from codemix.config.stages import ParlerTTSConfig
from codemix.domain.enums import Emotion, Lang

TENGLISH = (
    "Meeru oka date cheppandi. Salary delay valana ee problem undi, charges app lo choopistundi!"
)
_LATIN = re.compile(r"[A-Za-z]")


def _all_on(text: str, lang: Lang) -> str:
    return spoken_form(text, lang, transliterate=True, loanwords=True, spell_remaining=True)


def test_latin_tenglish_comes_out_entirely_in_telugu_script() -> None:
    spoken = _all_on("Meeru UPI dwara payment cheyavachu.", Lang.TE_EN)
    assert "మీరు" in spoken and "యూపీఐ" in spoken and "పేమెంట్" in spoken  # lexicon, acronym
    assert not _LATIN.search(spoken) and spoken.endswith(".")


def test_hinglish_comes_out_in_devanagari() -> None:
    spoken = _all_on("Aap kab tak payment kar payenge?", Lang.HI_EN)
    assert "पेमेंट" in spoken and "आप" in spoken and not _LATIN.search(spoken)


def test_with_every_flag_off_the_text_is_untouched() -> None:
    off = spoken_form(
        TENGLISH, Lang.TE_EN, transliterate=False, loanwords=False, spell_remaining=True
    )
    assert off == TENGLISH


def test_transliterate_alone_keeps_the_english_words_latin() -> None:
    spoken = spoken_form(
        TENGLISH, Lang.TE_EN, transliterate=True, loanwords=False, spell_remaining=True
    )
    assert "మీరు" in spoken and "date" in spoken and "problem" in spoken
    assert "choopistundi" in spoken  # spell_remaining needs both lexicon passes on


def test_loanwords_alone_keeps_the_romanized_telugu_latin() -> None:
    spoken = spoken_form(
        TENGLISH, Lang.TE_EN, transliterate=False, loanwords=True, spell_remaining=True
    )
    assert "డేట్" in spoken and "Meeru" in spoken and "choopistundi" in spoken


def test_spell_remaining_reads_what_both_lexicons_missed() -> None:
    spoken = _all_on(TENGLISH, Lang.TE_EN)
    assert "చూపిస్తుంది" in spoken and "వలన" in spoken and not _LATIN.search(spoken)
    kept = spoken_form(
        TENGLISH, Lang.TE_EN, transliterate=True, loanwords=True, spell_remaining=False
    )
    assert "choopistundi" in kept and "valana" in kept.split()


def test_acronyms_and_numbers_the_lexicons_lack_stay_as_written() -> None:
    spoken = spoken_form(
        "Meeru EMI 18th ki pay cheyandi.",
        Lang.TE_EN,
        transliterate=True,
        loanwords=True,
        spell_remaining=True,
        verbalize_numbers=False,
    )
    assert "ఈఎంఐ" in spoken and "18th" in spoken  # EMI is in the lexicon; 18th has digits


_DIGIT = re.compile(r"[0-9]")


def test_numbers_are_spoken_as_words_by_default() -> None:
    spoken = _all_on("Meeru EMI 18th ki ₹2,500 pay cheyandi.", Lang.TE_EN)
    assert "పద్దెనిమిదవ తేదీ" in spoken and "రెండు వేల ఐదు వందల రూపాయలు" in spoken
    assert not _DIGIT.search(spoken) and not _LATIN.search(spoken)
    hindi = _all_on("Aapki ₹4,650 ki EMI 6 tarikh ko due thi, aaj 10 hai.", Lang.HI_EN)
    assert "चार हज़ार छह सौ पचास रुपये" in hindi and "छह" in hindi and "दस" in hindi
    assert not _DIGIT.search(hindi)


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        (Lang.TE_EN, "Mee ₹4,800 EMI ippudu varaku raaledu andi."),
        (Lang.TE_EN, "Late fee overdue EMI meeda 2% per month, and oka EMI ki maximum ₹500."),
        (Lang.TE_EN, "2,000 ippudu app lo kattandi, 15th ki 3,000 ani note chesanu."),
        (Lang.HI_EN, "Calls sirf 8 baje subah se 7 baje shaam ke beech hote hain."),
        (Lang.HI_EN, "₹6,400 ka 2 percent, yaani ₹128."),
    ],
)
def test_survey_sentences_come_out_without_digits_or_latin(lang: Lang, text: str) -> None:
    spoken = _all_on(text, lang)
    assert not _DIGIT.search(spoken) and not _LATIN.search(spoken), spoken


def test_verbalize_alone_touches_only_the_numbers() -> None:
    spoken = spoken_form(
        "Meeru 18th ki ₹500 kattandi.",
        Lang.TE_EN,
        transliterate=False,
        loanwords=False,
        spell_remaining=False,
    )
    assert spoken == "Meeru పద్దెనిమిదవ తేదీ ki ఐదు వందల రూపాయలు kattandi."


def test_numbers_can_be_left_as_digits() -> None:
    text = "Meeru 18th ki ₹500 kattandi."
    off = spoken_form(
        text,
        Lang.TE_EN,
        transliterate=False,
        loanwords=False,
        spell_remaining=False,
        verbalize_numbers=False,
    )
    assert off == text


def test_english_sentences_keep_their_digits_through_the_front_end() -> None:
    spoken = spoken_form(
        "Your EMI of ₹2,500 is due on the 5th.",
        Lang.TE_EN,
        transliterate=False,
        loanwords=False,
        spell_remaining=False,
    )
    assert spoken == "Your EMI of ₹2,500 is due on the 5th."


def test_spoken_form_is_idempotent_on_numbers() -> None:
    once = _all_on("Mee ₹4,800 EMI 18th ki kattandi, 2% late fee undi.", Lang.TE_EN)
    assert _all_on(once, Lang.TE_EN) == once


@pytest.mark.parametrize("flags", list(itertools.product([False, True], repeat=3)))
def test_parler_speaks_exactly_the_shared_front_end_text(
    fake_backend: Any, flags: tuple[bool, bool, bool]
) -> None:
    transliterate, loanwords, spell_remaining = flags
    cfg = ParlerTTSConfig(
        transliterate=transliterate, loanwords=loanwords, spell_remaining=spell_remaining
    )
    ParlerTTS(cfg, backend=fake_backend).speak(TENGLISH, Emotion.NEUTRAL, Lang.TE_EN)
    spoken = spoken_form(
        TENGLISH,
        Lang.TE_EN,
        transliterate=transliterate,
        loanwords=loanwords,
        spell_remaining=spell_remaining,
    )
    expected = sentence_chunks(spoken, cfg.max_chars_per_chunk)
    assert [text for text, _ in fake_backend.calls] == expected and len(expected) == 2
