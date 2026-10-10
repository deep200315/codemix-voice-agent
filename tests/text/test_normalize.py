from codemix.text.normalize import normalize


def test_spec_example() -> None:
    assert normalize("Kal  ₹500 de dunga") == "kal 500 rupees de dunga"


def test_composed_and_decomposed_devanagari_match() -> None:
    precomposed = "\u092a\u095d\u093e\u0908"  # पढ़ाई with the single code point ढ़
    decomposed = "\u092a\u0922\u093c\u093e\u0908"  # पढ़ाई as ढ + nukta
    assert precomposed != decomposed
    assert normalize(precomposed) == normalize(decomposed)
    assert normalize(precomposed, for_scoring=True) == normalize(decomposed, for_scoring=True)


def test_native_script_is_preserved_by_default() -> None:
    assert normalize("Sir मेरी salary late आई है।") == "sir मेरी salary late आई है।"


def test_for_scoring_maps_scripts_together() -> None:
    assert normalize("कल", for_scoring=True) == normalize("kal", for_scoring=True)


def test_for_scoring_full_utterance() -> None:
    native = normalize("कल ₹५०० दूंगा, पक्का!", for_scoring=True)
    roman = normalize("Kal Rs. 500 doonga pakka", for_scoring=True)
    assert native == roman


def test_idempotent() -> None:
    for scoring in (False, True):
        once = normalize("Kal  ₹2,000 दूंगा!", for_scoring=scoring)
        assert normalize(once, for_scoring=scoring) == once
