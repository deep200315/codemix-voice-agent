from codemix.domain.enums import Lang
from codemix.text.romanized import is_romanized_indic


def test_hindi_lexicon() -> None:
    assert is_romanized_indic("nahi", Lang.HI_EN)
    assert is_romanized_indic("Hai", Lang.HI_EN)
    assert not is_romanized_indic("salary", Lang.HI_EN)


def test_telugu_lexicon() -> None:
    assert is_romanized_indic("ledu", Lang.TE_EN)
    assert not is_romanized_indic("ledu", Lang.HI_EN)
    assert not is_romanized_indic("payment", Lang.TE_EN)


def test_ambiguous_english_words_are_not_indic() -> None:
    for word in ("to", "the", "me", "hi", "is"):
        assert not is_romanized_indic(word, Lang.HI_EN)
