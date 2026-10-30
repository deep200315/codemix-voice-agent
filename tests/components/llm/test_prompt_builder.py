import json

from codemix.components.llm.prompt_builder import (
    OPENING_USER_MESSAGE,
    build_messages,
    caller_lang,
)
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk


def _system(prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk]) -> str:
    return build_messages(prompt.scenario, prompt.system_prompt, history, chunks)[0].content


def test_roles_follow_history(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk]
) -> None:
    msgs = build_messages(prompt.scenario, prompt.system_prompt, history, chunks)
    assert [m.role for m in msgs] == ["system", "assistant", "user"]
    assert msgs[2].content == "Salary late aayi hai, thoda time chahiye."


def test_agent_turns_are_rendered_as_reply_json(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk]
) -> None:
    agent = build_messages(prompt.scenario, prompt.system_prompt, history, chunks)[1]
    reply = AgentReply.from_json(agent.content)
    assert reply.text == "Namaste, main Priya bol rahi hoon."
    assert reply.emotion.value == "cheerful" and reply.action is Action.CONTINUE


def test_system_embeds_prompt_persona_and_policy(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk]
) -> None:
    system = _system(prompt, history, chunks)
    assert system.startswith(prompt.system_prompt)
    assert "You are Priya" in system and "never threatening" in system
    assert '"loan waived"' in system
    assert "3 angry caller turns" in system and "legal threat" in system


def test_system_lists_chunks_with_ids(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk]
) -> None:
    assert "[p1] (kb/policy.md) Extensions up to 14 days, once per loan." in _system(
        prompt, history, chunks
    )


def test_no_context_says_so(prompt: ScenarioPrompt, history: list[Turn]) -> None:
    assert "none retrieved" in _system(prompt, history, [])


def test_system_embeds_exact_schema(prompt: ScenarioPrompt, history: list[Turn]) -> None:
    system = _system(prompt, history, [])
    assert json.dumps(AgentReply.model_json_schema(), ensure_ascii=False) in system


def test_schema_actions_restricted_to_scenario(prompt: ScenarioPrompt, history: list[Turn]) -> None:
    scenario = prompt.scenario.model_copy(
        update={"allowed_actions": (Action.CONTINUE, Action.END_CALL)}
    )
    system = build_messages(scenario, prompt.system_prompt, history, [])[0].content
    assert "Allowed action values: continue, end_call." in system
    assert "escalate_human" not in system
    assert "Allowed emotion values: neutral, empathetic, cheerful, firm, apologetic." in system


def test_language_follows_latest_caller_turn(prompt: ScenarioPrompt, history: list[Turn]) -> None:
    te = [*history, Turn(speaker=Speaker.USER, text="Naaku konchem time kavali", lang=Lang.TE_EN)]
    assert caller_lang(prompt.scenario, te) is Lang.TE_EN
    assert "Tenglish" in _system(prompt, te, [])
    assert "Hinglish" in _system(prompt, history, [])


def test_language_section_keeps_the_sft_wording(
    prompt: ScenarioPrompt, history: list[Turn]
) -> None:
    # Every SFT row was rendered with this line; caller turns reach the model romanized, so
    # "their script" is Latin (the adapter copies the caller's script whatever the line says).
    assert "Mirror their script and keep English words they use" in _system(prompt, history, [])


def test_empty_history_gets_an_opening_user_message(prompt: ScenarioPrompt) -> None:
    msgs = build_messages(prompt.scenario, prompt.system_prompt, [], [])
    assert [m.role for m in msgs] == ["system", "user"]
    assert msgs[1].content == OPENING_USER_MESSAGE
