from typing import Any

from codemix.components.llm.chat_llm import ChatLLM
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Emotion
from codemix.domain.llm import Completion
from codemix.domain.retrieval import Chunk
from codemix.interfaces.llm import LLM


def test_reply_runs_prompt_chat_and_parser(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk], fake_chat: Any
) -> None:
    llm = ChatLLM(fake_chat, prompt, max_tokens=64, temperature=0.1)
    assert isinstance(llm, LLM)
    reply = llm.reply(history, chunks)
    assert reply.emotion is Emotion.EMPATHETIC and reply.citations == ("p1",)
    messages, max_tokens, temperature = fake_chat.calls[0]
    assert messages[0].role == "system" and "[p1]" in messages[0].content
    assert (max_tokens, temperature) == (64, 0.1)


def test_status_flags_actions_outside_the_scenario(
    prompt: ScenarioPrompt, history: list[Turn]
) -> None:
    scenario = prompt.scenario.model_copy(update={"allowed_actions": (Action.CONTINUE,)})
    narrowed = ScenarioPrompt(scenario, prompt.system_prompt)
    llm = ChatLLM(
        lambda m, n, t: '{"text": "Bye", "action": "end_call"}',
        narrowed,
        max_tokens=8,
        temperature=0,
    )
    res = llm.reply_with_status(history, [])
    assert not res.ok and res.reply.action is Action.CONTINUE


def test_garbage_output_still_yields_a_reply(prompt: ScenarioPrompt, history: list[Turn]) -> None:
    llm = ChatLLM(lambda m, n, t: "", prompt, max_tokens=8, temperature=0)
    res = llm.reply_with_status(history, [])
    assert not res.ok and res.reply.action is Action.CONTINUE and res.reply.text


def test_finish_reason_passes_through_from_a_completion_fn(
    prompt: ScenarioPrompt, history: list[Turn]
) -> None:
    def cut_off(messages: Any, max_tokens: int, temperature: float) -> Completion:
        return Completion(text='{"text": "Ji, aap', finish_reason="length")

    res = ChatLLM(cut_off, prompt, max_tokens=8, temperature=0).reply_with_status(history, [])
    assert res.finish_reason == "length" and res.reply.text == "Ji, aap"
    plain = ChatLLM(lambda m, n, t: '{"text": "Ji."}', prompt, max_tokens=8, temperature=0)
    assert plain.reply_with_status(history, []).finish_reason is None  # a ChatFn cannot tell


def test_finish_reason_survives_citation_normalization(
    prompt: ScenarioPrompt, history: list[Turn], chunks: list[Chunk]
) -> None:
    def stop(messages: Any, max_tokens: int, temperature: float) -> Completion:
        return Completion(text='{"text": "Ji.", "citations": ["[p1]"]}', finish_reason="stop")

    res = ChatLLM(stop, prompt, max_tokens=8, temperature=0).reply_with_status(history, chunks)
    assert res.reply.citations == ("p1",) and res.finish_reason == "stop"
