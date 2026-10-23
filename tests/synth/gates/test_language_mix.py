from collections.abc import Callable

import pytest

from codemix.domain.enums import Lang
from codemix.domain.synth import SynthPersona, SynthRow
from codemix.synth.gates.language_mix import LanguageMixGate, indic_share

MakeRow = Callable[..., SynthRow]


def test_indic_share_counts_romanized_and_native_tokens() -> None:
    assert indic_share("meri salary late hai", Lang.HI_EN) == 0.5
    assert indic_share("मेरी salary late है", Lang.HI_EN) == 0.5
    assert indic_share("500 !!", Lang.HI_EN) is None


def test_hinglish_row_matching_persona_passes(make_row: MakeRow) -> None:
    assert LanguageMixGate()(make_row()) is None


def test_pure_english_row_is_rejected(make_row: MakeRow) -> None:
    row = make_row(
        "I understand, could you tell me when you will be able to pay the amount",
        "My salary has not come yet so I cannot pay right now",
    )
    rejection = LanguageMixGate()(row)
    assert rejection is not None
    assert rejection.reason == "language_mix"


def test_wrong_native_script_is_rejected(make_row: MakeRow) -> None:
    # Telugu script in a Hinglish persona's dialogue.
    rejection = LanguageMixGate()(make_row("మీరు payment ఎప్పుడు చేస్తారు"))
    assert rejection is not None and "telugu" in rejection.detail


def test_tenglish_persona_uses_telugu_lexicon(make_row: MakeRow) -> None:
    te = SynthPersona(lang=Lang.TE_EN, english_share=0.4, mood="calm", age_band="41-60")
    row = make_row(
        "Sare andi, meeru payment eppudu chestaru? Nenu oka date fix chestanu",
        "Naa salary inka raaledu andi, next week istanu",
        persona=te,
    )
    assert LanguageMixGate()(row) is None


def test_tolerance_is_configurable(make_row: MakeRow) -> None:
    english_heavy = SynthPersona(lang=Lang.HI_EN, english_share=0.9, mood="calm", age_band="18-25")
    row = make_row(persona=english_heavy)
    assert LanguageMixGate(tolerance=0.1)(row) is not None
    assert LanguageMixGate(tolerance=0.9)(row) is None


def test_acronyms_count_as_english_not_telugu() -> None:
    from codemix.domain.enums import Lang
    from codemix.synth.gates.language_mix import indic_share

    # "EMI" lowercases to the Telugu word "emi" ("what"); as an acronym it is English.
    assert indic_share("EMI UPI NACH", Lang.TE_EN) == 0.0
    assert indic_share("emi ledu", Lang.TE_EN) == 1.0


def test_inserted_currency_words_do_not_count() -> None:
    from codemix.domain.enums import Lang
    from codemix.synth.gates.language_mix import indic_share

    # normalize() turns "₹500" into "500 rupees"; only the words actually written count.
    assert indic_share("₹500 kattanu", Lang.TE_EN) == 1.0


def test_common_tenglish_verbs_are_recognised() -> None:
    from codemix.domain.enums import Lang
    from codemix.synth.gates.language_mix import indic_share

    assert indic_share("payment cheyyandi kavali", Lang.TE_EN) == pytest.approx(2 / 3)
