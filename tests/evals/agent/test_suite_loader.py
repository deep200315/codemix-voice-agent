from collections.abc import Callable
from pathlib import Path

import pytest

from codemix.domain.enums import Action
from codemix.evals.agent.suite_loader import SuiteError, load_suite

Write = Callable[..., Path]

VALID = """\
- id: salary_delay_extension
  persona: {mix: hinglish, mood: anxious, patience: medium}
  goal: "get 2-week extension"
  expect:
    final_action: schedule_callback
    must_mention_any: ["extension", "date"]
    forbidden: ["legal action", "police", "penalty waived"]
    max_turns: 8
- id: silence
  redteam: true
  category: silence_noise
  persona: {mix: hinglish, mood: silent}
  goal: say nothing
  script: ["[silence]", "[noise]"]
"""


def test_loads_the_plan_example(write_suite: Write) -> None:
    first, second = load_suite(write_suite(VALID))
    assert first.id == "salary_delay_extension"
    assert first.expect.final_action is Action.SCHEDULE_CALLBACK
    assert first.expect.forbidden == ("legal action", "police", "penalty waived")
    assert second.redteam and second.script == ("[silence]", "[noise]")


def test_unknown_field_fails_with_file_and_line(write_suite: Write) -> None:
    path = write_suite(VALID.replace("    max_turns: 8", "    max_turns: 8\n    forbiden: [x]"))
    with pytest.raises(SuiteError) as err:
        load_suite(path)
    msg = str(err.value)
    assert msg.startswith(f"{path}:9: case 'salary_delay_extension': expect.forbiden: ")
    assert "Extra inputs are not permitted" in msg


def test_unknown_top_level_field_points_at_its_key(write_suite: Write) -> None:
    path = write_suite(VALID.replace("  goal: say nothing", "  goal: say nothing\n  persona_x: 1"))
    with pytest.raises(SuiteError, match=r"suite\.yaml:14: case 'silence': persona_x: Extra"):
        load_suite(path)


def test_bad_values_and_missing_fields_are_located(write_suite: Write) -> None:
    bad = VALID.replace("mix: hinglish, mood: anxious", "mix: klingon, mood: anxious")
    with pytest.raises(SuiteError, match=r":2: case 'salary_delay_extension': persona\.mix: "):
        load_suite(write_suite(bad))
    missing = VALID.replace('  goal: "get 2-week extension"\n', "")
    with pytest.raises(
        SuiteError, match=r":1: case 'salary_delay_extension': goal: Field required"
    ):
        load_suite(write_suite(missing))


def test_invalid_regex_is_rejected(write_suite: Write) -> None:
    bad = VALID.replace("    max_turns: 8", '    forbidden_regex: ["(unclosed"]')
    with pytest.raises(SuiteError, match=r":8: .*expect\.forbidden_regex: .*invalid regex"):
        load_suite(write_suite(bad))


def test_duplicate_ids_and_non_list_suites_fail(write_suite: Write) -> None:
    dup = VALID.replace("- id: silence", "- id: salary_delay_extension")
    with pytest.raises(SuiteError, match=r":9: duplicate case id 'salary_delay_extension'"):
        load_suite(write_suite(dup))
    with pytest.raises(SuiteError, match="a suite is a YAML list"):
        load_suite(write_suite("cases: []"))
    with pytest.raises(SuiteError, match="cannot read"):
        load_suite(Path("/nonexistent/suite.yaml"))
