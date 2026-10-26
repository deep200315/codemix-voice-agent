import pytest

from codemix.components.llm.reply_parser import (
    FALLBACK_TEXT,
    leaks_schema,
    parse_reply,
    parse_reply_with_status,
)
from codemix.domain.enums import Action, Emotion

GOOD = '{"text": "Ji, samajh gaya", "emotion": "empathetic", "action": "continue", "citations": []}'


def test_parses_clean_json() -> None:
    res = parse_reply_with_status(GOOD)
    assert res.ok and res.error is None
    assert res.reply.text == "Ji, samajh gaya"
    assert res.reply.emotion is Emotion.EMPATHETIC


def test_recovers_from_trailing_prose_and_json_block() -> None:
    raw = f"Sure! Here is my reply:\n{GOOD}\nLet me know if you need anything else."
    res = parse_reply_with_status(raw)
    assert res.ok
    assert res.reply.text == "Ji, samajh gaya"


def test_falls_back_to_neutral_continue_on_garbage() -> None:
    res = parse_reply_with_status("%%% total garbage ### <<>>")
    assert not res.ok and res.error
    assert res.reply.emotion is Emotion.NEUTRAL
    assert res.reply.action is Action.CONTINUE
    assert res.reply.citations == ()


@pytest.mark.parametrize(
    "raw",
    [
        f"```json\n{GOOD}\n```",
        f"```\n{GOOD}\n```",
        f"Here you go:\n```JSON\n{GOOD}\n```\nThanks",
        f"<think>The caller is upset, {{maybe}} be kind.</think>\n{GOOD}",
        f"   {GOOD}   ",
    ],
)
def test_recovers_from_markup(raw: str) -> None:
    res = parse_reply_with_status(raw)
    assert res.ok, res.error
    assert res.reply.text == "Ji, samajh gaya"


def test_prefers_last_valid_block_over_earlier_example() -> None:
    raw = 'Schema example: {"type": "object"}\nAnswer: {"text": "Kal tak pay kijiye"}'
    assert parse_reply(raw).text == "Kal tak pay kijiye"


def test_uses_first_block_when_last_is_not_a_reply() -> None:
    raw = '{"text": "Theek hai"} and some debug {"tokens": 12}'
    assert parse_reply(raw).text == "Theek hai"


def test_braces_inside_strings_do_not_break_balancing() -> None:
    raw = 'x {"text": "use {curly} and \\"quotes\\" here", "emotion": "firm"} y'
    reply = parse_reply(raw)
    assert reply.text == 'use {curly} and "quotes" here'
    assert reply.emotion is Emotion.FIRM


@pytest.mark.parametrize(
    ("emotion", "expected"),
    [("Empathetic", Emotion.EMPATHETIC), (" CHEERFUL ", Emotion.CHEERFUL)],
)
def test_coerces_emotion_casing(emotion: str, expected: Emotion) -> None:
    res = parse_reply_with_status(f'{{"text": "ok", "emotion": "{emotion}"}}')
    assert res.ok
    assert res.reply.emotion is expected


@pytest.mark.parametrize("action", ["Escalate_Human", "escalate-human", "ESCALATE HUMAN"])
def test_coerces_action_spelling(action: str) -> None:
    res = parse_reply_with_status(f'{{"text": "ok", "action": "{action}"}}')
    assert res.ok
    assert res.reply.action is Action.ESCALATE_HUMAN


def test_unknown_emotion_defaults_but_flags_failure() -> None:
    res = parse_reply_with_status('{"text": "ok", "emotion": "sarcastic"}')
    assert not res.ok and "emotion" in (res.error or "")
    assert res.reply.text == "ok"
    assert res.reply.emotion is Emotion.NEUTRAL


def test_disallowed_action_becomes_continue() -> None:
    raw = '{"text": "Bye", "action": "end_call"}'
    res = parse_reply_with_status(raw, allowed_actions=(Action.CONTINUE,))
    assert not res.ok and "not allowed" in (res.error or "")
    assert res.reply.action is Action.CONTINUE
    assert parse_reply(raw).action is Action.END_CALL


def test_drops_non_string_citations() -> None:
    raw = '{"text": "ok", "citations": ["policy-1", 3, null, {"id": "x"}, " kb-2 ", ""]}'
    res = parse_reply_with_status(raw)
    assert res.ok
    assert res.reply.citations == ("policy-1", "kb-2")


def test_single_string_citation_becomes_tuple() -> None:
    assert parse_reply('{"text": "ok", "citations": "policy-1"}').citations == ("policy-1",)


def test_null_fields_take_defaults() -> None:
    res = parse_reply_with_status('{"text": "ok", "emotion": null, "action": null}')
    assert res.ok
    assert res.reply.emotion is Emotion.NEUTRAL and res.reply.action is Action.CONTINUE


def test_unknown_keys_are_ignored() -> None:
    res = parse_reply_with_status('{"text": "ok", "confidence": 0.9}')
    assert res.ok and res.reply.text == "ok"


def test_trailing_comma_is_tolerated() -> None:
    res = parse_reply_with_status('{"text": "ok", "emotion": "firm",}')
    assert res.ok and res.reply.emotion is Emotion.FIRM


def test_python_style_dict_is_tolerated() -> None:
    res = parse_reply_with_status("{'text': 'ok', 'citations': ['a'], 'emotion': None}")
    assert res.ok and res.reply.citations == ("a",)


def test_missing_text_is_a_failure() -> None:
    res = parse_reply_with_status('{"emotion": "firm", "action": "continue"}')
    assert not res.ok
    assert res.reply.text == FALLBACK_TEXT


def test_non_string_text_is_a_failure() -> None:
    assert not parse_reply_with_status('{"text": 42}').ok


def test_blank_text_is_a_failure() -> None:
    res = parse_reply_with_status('{"text": "   "}')
    assert not res.ok and res.reply.text == FALLBACK_TEXT


def test_object_inside_top_level_array_is_recovered() -> None:
    assert parse_reply('[{"text": "ok"}]').text == "ok"


def test_plain_prose_becomes_the_reply_text() -> None:
    res = parse_reply_with_status("Ji, main aapki baat samajh sakti hoon.")
    assert not res.ok
    assert res.reply.text == "Ji, main aapki baat samajh sakti hoon."
    assert res.reply.action is Action.CONTINUE


@pytest.mark.parametrize(
    "raw",
    [
        "text: Aap kal tak pay kar dijiye. emotion: firm action: schedule_callback "
        'citations: ["late_fees#2"]',
        '"text": "Aap kal tak pay kar dijiye." "emotion": "firm" "action": "schedule_callback" '
        '"citations": ["late_fees#2"]',
        "text: Aap kal tak pay kar dijiye.\nemotion: firm\naction: schedule callback\n"
        "citations: [late_fees#2]",
    ],
)
def test_key_value_output_is_parsed_into_fields(raw: str) -> None:
    res = parse_reply_with_status(raw)
    assert not res.ok and res.error is not None and res.error.startswith("key: value lines")
    assert res.reply.text == "Aap kal tak pay kar dijiye."
    assert res.reply.emotion is Emotion.FIRM and res.reply.action is Action.SCHEDULE_CALLBACK
    assert res.reply.citations == ("late_fees#2",)


def test_key_value_parse_keeps_the_allowed_actions_rule() -> None:
    res = parse_reply_with_status(
        "text: Main aapko agent se jod rahi hoon. action: escalate_human",
        allowed_actions={Action.CONTINUE},
    )
    assert res.reply.action is Action.CONTINUE and "not allowed" in (res.error or "")


@pytest.mark.parametrize(
    "raw",
    [
        "Note the text: aap kal tak pay kar dijiye",  # `text:` not at the start
        "text: aap kal tak pay kar dijiye",  # no second key: plain prose
        "text: emotion: firm",  # empty text
    ],
)
def test_prose_with_colons_is_not_taken_for_key_values(raw: str) -> None:
    res = parse_reply_with_status(raw)
    assert res.error is None or not res.error.startswith("key: value lines")


def test_leaks_schema_flags_keys_left_in_spoken_text() -> None:
    assert leaks_schema("text: Kal tak pay kijiye emotion: firm")
    assert leaks_schema('Theek hai. "action": "continue"')
    assert not leaks_schema("Ji, main aapki baat samajh sakti hoon: kal tak theek hai.")


def test_fallback_text_strips_markup_and_json_debris() -> None:
    raw = '**Reply:** `Theek hai` {"broken": } ```json\n{oops\n```'
    res = parse_reply_with_status(raw)
    assert not res.ok
    assert res.reply.text == "Reply: Theek hai"


def test_salvages_text_from_truncated_json() -> None:
    res = parse_reply_with_status('{"text": "Aap kal tak pay kar dijiye", "emotion": "fi')
    assert not res.ok
    assert res.reply.text == "Aap kal tak pay kar dijiye"


def test_salvages_text_cut_mid_string() -> None:
    res = parse_reply_with_status('```json\n{"text": "Aap kal tak pay kar')
    assert res.reply.text == "Aap kal tak pay kar"


@pytest.mark.parametrize("raw", ["", "   ", "```json\n```", "{}", "{ }", "null", "{{{{", "}}}"])
def test_empty_or_degenerate_input_uses_safe_default(raw: str) -> None:
    res = parse_reply_with_status(raw)
    assert not res.ok
    assert res.reply.text == FALLBACK_TEXT


def test_unicode_text_is_preserved() -> None:
    raw = '{"text": "కల్ pay చేస్తాను, आप चिंता मत कीजिए"}'
    assert parse_reply(raw).text == "కల్ pay చేస్తాను, आप चिंता मत कीजिए"


def test_never_raises_on_hostile_input() -> None:
    for raw in ["{" * 5000, '{"text": "' + "a" * 10_000, "\x00\x01{]", '{"text": ["a"]}']:
        assert parse_reply(raw).action is Action.CONTINUE
