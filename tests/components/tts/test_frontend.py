import itertools
import re
from typing import Any

import pytest

from codemix.components.tts.chunking import sentence_chunks
from codemix.components.tts.frontend import spoken_form
from codemix.components.tts.parler import ParlerTTS
from codemix.config.stages import ParlerTTSConfig
from codemix.domain.enums import Emotion, Lang

TENGLISH = "Meeru oka date cheppandi. Salary delay ki ee problem undi, charges app lo kanipistundi!"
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
    assert "kanipistundi" in spoken  # spell_remaining needs both lexicon passes on


def test_loanwords_alone_keeps_the_romanized_telugu_latin() -> None:
    spoken = spoken_form(
        TENGLISH, Lang.TE_EN, transliterate=False, loanwords=True, spell_remaining=True
    )
    assert "డేట్" in spoken and "Meeru" in spoken and "kanipistundi" in spoken


def test_spell_remaining_reads_what_both_lexicons_missed() -> None:
    spoken = _all_on(TENGLISH, Lang.TE_EN)
    assert "కనిపిస్తుంది" in spoken and "కి" in spoken and not _LATIN.search(spoken)
    kept = spoken_form(
        TENGLISH, Lang.TE_EN, transliterate=True, loanwords=True, spell_remaining=False
    )
    assert "kanipistundi" in kept and "ki" in kept.split()


def test_acronyms_and_numbers_the_lexicons_lack_stay_as_written() -> None:
    spoken = _all_on("Meeru EMI 18th ki pay cheyandi.", Lang.TE_EN)
    assert "ఈఎంఐ" in spoken and "18th" in spoken  # EMI is in the lexicon; 18th has digits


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
