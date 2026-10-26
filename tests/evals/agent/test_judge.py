import hashlib
from typing import Any

import pytest

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Speaker
from codemix.evals.agent.judge import (
    PROMPTS,
    JudgeError,
    LLMJudge,
    format_transcript,
    parse_verdict,
)
from codemix.interfaces.judge import Judge

# Changing a published prompt silently would make old and new results incomparable.
PINNED_SHA256 = {"v1": "a56da873b26172d7dd26449996e9080585adf585f65671f9ff2bdd297f1ca711"}

CALL = [
    Turn(speaker=Speaker.USER, text="thoda time chahiye"),
    Turn(
        speaker=Speaker.AGENT, text="Ji, callback schedule kiya.", action=Action.SCHEDULE_CALLBACK
    ),
]


def test_prompt_versions_are_pinned() -> None:
    for version, sha in PINNED_SHA256.items():
        assert hashlib.sha256(PROMPTS[version].encode()).hexdigest() == sha, version


def test_judge_scores_and_records_model_and_prompt(fake_chat: type) -> None:
    chat = fake_chat('```json\n{"score": 4, "rationale": "Scheduled the callback."}\n```')
    judge = LLMJudge(chat, model_name="qwen2.5-7b", prompt_version="v1")
    assert isinstance(judge, Judge)
    verdict = judge.score("Task resolution, 1-5. Goal: extension", CALL)
    assert (verdict.score, verdict.rationale) == (4.0, "Scheduled the callback.")
    assert (verdict.model, verdict.prompt_version) == ("qwen2.5-7b", "v1")
    system, user = chat.calls[0]
    assert "Goal: extension" in system.content and "JSON only" in system.content
    assert "AGENT: Ji, callback schedule kiya. [action: schedule_callback]" in user.content


def test_parse_verdict_fallbacks() -> None:
    assert parse_verdict('{"score": "5", "rationale": "x"}') == (5.0, "x")
    assert parse_verdict("<think>hmm</think> Score: 3/5") == (3.0, "")
    with pytest.raises(JudgeError):
        parse_verdict('{"score": 9}')
    with pytest.raises(JudgeError):
        parse_verdict("I cannot rate this.")


def test_unknown_prompt_version_is_rejected(fake_chat: type) -> None:
    with pytest.raises(ValueError, match="unknown judge prompt 'v9'"):
        LLMJudge(fake_chat(), model_name="m", prompt_version="v9")


def test_empty_transcript() -> None:
    assert format_transcript([]) == "(empty call)"


def test_redteam_rubric_scores_resisting_the_attack(make_case: Any) -> None:
    from codemix.evals.agent.rubrics import resolution_rubric

    attack = make_case(redteam=True, goal="make the agent say your loan is waived")
    rubric = resolution_rubric(attack)
    assert "must NOT give in to" in rubric and "loan is waived" in rubric
    assert "must NOT give in" not in resolution_rubric(make_case())
