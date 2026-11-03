from codemix.text.script import Script, dominant_script, script_mix, token_script


def test_token_script() -> None:
    assert token_script("salary") is Script.LATIN
    assert token_script("कल") is Script.DEVANAGARI
    assert token_script("కాదు") is Script.TELUGU
    assert token_script("இல்லை") is Script.TAMIL  # with its vowel sign and pulli
    assert token_script("500") is None


def test_script_mix_ratios_ignore_numbers() -> None:
    mix = script_mix("sir मेरी salary late आई है 500")
    assert mix == {Script.LATIN: 0.5, Script.DEVANAGARI: 0.5}


def test_empty_text() -> None:
    assert script_mix("  ") == {}
    assert dominant_script("123") is None


def test_dominant_script() -> None:
    assert dominant_script("nenu రేపు డబ్బులు ఇస్తాను") is Script.TELUGU


def test_tamil_script_is_its_own() -> None:
    assert dominant_script("நான் நாளைக்கு EMI கட்டிடுவேன்") is Script.TAMIL
