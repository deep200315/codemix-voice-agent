from pathlib import Path

import pytest

from codemix.domain.enums import Lang
from codemix.text.loanwords import (
    LOANWORDS_PATH,
    Loanwords,
    SpellStats,
    default_loanwords,
    load_loanwords,
    spell_loanwords,
)
from codemix.text.native_script import to_native_script
from codemix.text.romanized import is_romanized_indic


def test_packaged_lexicon_loads_and_covers_the_domain() -> None:
    lex = default_loanwords()
    assert len(lex) > 2000
    assert lex.spelling("payment", Lang.TE_EN) == "పేమెంట్"
    assert lex.spelling("Payment", Lang.HI_EN) == "पेमेंट"  # words match case-insensitively
    assert lex.spelling("EMI", Lang.TE_EN) == "ఈఎంఐ"  # acronyms letter by letter...
    assert lex.spelling("emi", Lang.TE_EN) is None  # ...and only in their exact case
    assert lex.spelling("UPI", Lang.HI_EN) == "यूपीआई"
    assert lex.spelling("Priya", Lang.TE_EN) == "ప్రియ"


def test_spelling_keeps_punctuation_numbers_and_unknown_words() -> None:
    stats = SpellStats()
    text = "మీ EMI రెండు నెలలుగా pending లో ఉంది, 18th ki payment, okay?"
    out = spell_loanwords(text, Lang.TE_EN, stats=stats)
    assert out == "మీ ఈఎంఐ రెండు నెలలుగా పెండింగ్ లో ఉంది, 18th ki పేమెంట్, ఓకే?"
    assert stats.converted == 4 and stats.missed == ["ki"]  # "ki" is romanized Telugu


def test_runs_after_native_script_so_romanized_words_keep_their_reading() -> None:
    # "hi" is a greeting in English but ही in Hindi: native_script converts the Hindi first.
    native = to_native_script("sir, aapka payment late hai, app se pay kar dijiye", Lang.HI_EN)
    out = spell_loanwords(native, Lang.HI_EN)
    for word in ("पेमेंट", "लेट", "ऐप", "पे", "है"):
        assert word in out
    assert "payment" not in out and "app" not in out


def test_acronyms_are_not_romanized_indic_words() -> None:
    assert is_romanized_indic("emi", Lang.TE_EN)  # ఏమి, "what"
    assert not is_romanized_indic("EMI", Lang.TE_EN)
    assert not is_romanized_indic("UPI", Lang.HI_EN)
    assert is_romanized_indic("Haan", Lang.HI_EN)  # capitalized words still count


def test_lexicon_file_is_well_formed_and_validated(tmp_path: Path) -> None:
    header = LOANWORDS_PATH.read_text(encoding="utf-8").splitlines()[0]
    assert header.split("\t")[:5] == ["word", "te", "hi", "ta", "kind"]
    bad = tmp_path / "bad.tsv"
    bad.write_text("word\tte\thi\tkind\tnote\nloan\tలోన్\t\tword\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing a spelling"):
        load_loanwords(bad)
    dup = tmp_path / "dup.tsv"
    dup.write_text(
        "word\tte\thi\tkind\tnote\nloan\tలోన్\tलोन\tword\t\nLoan\tలోన్\tलोन\tword\t\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_loanwords(dup)
    no_ta = tmp_path / "no_ta.tsv"  # a `ta` column, once there, must be filled
    no_ta.write_text("word\tte\thi\tta\tkind\tnote\nloan\tలోన్\tलोन\t\tword\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing a spelling"):
        load_loanwords(no_ta)
    old = tmp_path / "old.tsv"  # without the column the lexicon has no Tamil spellings
    old.write_text("word\tte\thi\tkind\tnote\nloan\tలోన్\tलोन\tword\t\n", encoding="utf-8")
    assert load_loanwords(old).spelling("loan", Lang.TA_EN) is None


def test_custom_lexicon_and_acronym_shape() -> None:
    lex = Loanwords(words={"ok": {Lang.TE_EN: "ఓకే", Lang.HI_EN: "ओके"}}, acronyms={})
    assert spell_loanwords("ok OK", Lang.TE_EN, lex) == "ఓకే OK"  # "OK" looks like an acronym
    acr = Loanwords(words={}, acronyms={"OK": {Lang.TE_EN: "ఓకే", Lang.HI_EN: "ओके"}})
    assert spell_loanwords("ok OK", Lang.TE_EN, acr) == "ok ఓకే"
