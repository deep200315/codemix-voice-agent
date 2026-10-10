from codemix.data.tagging import mix_tags


def test_mix_tags() -> None:
    assert mix_tags("मेरा File menu खोलो") == ("code_mixed",)
    assert mix_tags("मेरा नाम है") == ("monolingual",)
    assert mix_tags("click here") == ("monolingual",)
