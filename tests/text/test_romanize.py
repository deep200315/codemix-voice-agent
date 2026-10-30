from codemix.domain.enums import Lang
from codemix.text.loanwords import Loanwords
from codemix.text.romanize import has_native_script, romanize, romanize_word


def test_telugu_words_keep_their_vowel_length_in_everyday_spelling() -> None:
    assert romanize("నాకు మీరు పేరు రాలేదు ఊరు") == "naaku meeru peru raaledu ooru"
    assert romanize("చెప్పండి సంపాదన వారం కష్టం") == "cheppandi sampaadana vaaram kashtam"
    assert romanize("ఋణం జ్ఞానం ఛత్రి ఐదు ఔను") == "rinam gnaanam chhatri aidu aunu"


def test_hindi_words_drop_the_schwa_and_end_the_way_hinglish_writes_them() -> None:
    assert romanize("आपका नमस्ते कल नहीं हूँ") == "aapka namaste kal nahin hoon"
    assert romanize("दीजिये समझ पंद्रह थोड़ा लड़का") == "dijiye samajh pandrah thoda ladka"
    assert romanize("मैंने पहले ही भर दिया है") == "mainne pahle hi bhar diya hai"


def test_english_loanwords_come_back_as_english_through_the_lexicon() -> None:
    assert romanize("మీ ఈఎంఐ డ్యూ డేట్ పదిహేనో తేదీ") == "mee EMI due date padiheno tedee"
    assert romanize("మీరు యూపీఐ ద్వారా పేమెంట్ చేయవచ్చు.") == "meeru UPI dvaaraa payment cheyavachchu."
    hindi = romanize("18th को पेमेंट किया था, सैलरी late आई")
    assert hindi == "18th ko payment kiya tha, salary late aai"


def test_native_function_words_are_not_mistaken_for_loanwords() -> None:
    # "లో" spells the English "low" and "ही" the English "he", but here they are Telugu / Hindi.
    assert romanize("payment pending లో ఉంది") == "payment pending lo undi"
    assert romanize("पहले ही कम मिल पास से पर") == "pahle hi kam mil paas se par"


def test_latin_digits_punctuation_and_whitespace_are_untouched() -> None:
    text = "hello andi, nenu ravi.  20th ki ₹500 kadathanu!"
    assert romanize(text) == text
    assert romanize('హాయండి, (నాకు) "EMI" pending!') == 'haayandi, (naaku) "EMI" pending!'
    assert romanize("") == ""


def test_the_collapsed_call_transcript_reads_like_tenglish() -> None:
    assert (
        romanize("హాయండి నా పేరు తనుష నాకు యమందు సేల్రీర్ రాలేదు")
        == "haayandi naa peru tanusha naaku yamandu selreer raaledu"
    )


def test_a_custom_lexicon_and_script_detection() -> None:
    lex = Loanwords(words={"loan": {Lang.TE_EN: "లోన్", Lang.HI_EN: "लोन"}}, acronyms={})
    assert romanize_word("లోన్", lex) == "loan"
    assert romanize_word("పేమెంట్", lex) == "pement"  # not in this lexicon: phonetic reading
    assert has_native_script("hello అండి") and not has_native_script("hello andi 123")


def test_mixed_script_tokens_are_romanized_piecewise_and_nothing_native_survives() -> None:
    assert romanize("EMIకి 500 rupeesకి pending లో ఉంది।") == "EMIki 500 rupeeski pending lo undi।"
    assert romanize("నేను\u200c రవి") == "nenu ravi"  # joiners are dropped
    out = romanize("ఈ\u0c4d weird")  # a vowel with a stray virama: the fallback still clears it
    assert not has_native_script(out)
