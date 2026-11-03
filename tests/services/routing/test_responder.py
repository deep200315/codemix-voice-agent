import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from codemix.components.llm.chat_llm import ChatLLM
from codemix.components.llm.reply_parser import FALLBACK_TEXT
from codemix.components.llm.scenario_prompt import load_scenario_prompt
from codemix.config.routing import RouterConfig
from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import SessionState, Turn
from codemix.domain.enums import Action, Lang, Route, Speaker, StageName, ViolationKind
from codemix.domain.llm import Message
from codemix.domain.transcript import Transcript
from codemix.services.dialogue.canned import (
    CLARIFY_REPLY,
    HANDOFF_REPLY,
    clarify_reply,
    handoff_reply,
    rephrase_reply,
)
from codemix.services.dialogue.manager import DialogueManager
from codemix.services.dialogue.responder import Responder, TurnInput
from codemix.services.dialogue.signals import detect_signals
from codemix.services.dialogue.timing import null_timer
from codemix.services.guard.guard import FEEDBACK_CHUNK_ID, Guard
from codemix.services.pipeline.tracer import Tracer
from codemix.services.routing.learned import FEATURE_NAMES, LearnedRouter
from codemix.services.routing.responder import RoutedResponder
from codemix.services.routing.turn_router import TurnRouter
from codemix.text.romanize import romanize

MakeLLM = Callable[..., Any]
WAIVER = "Chinta mat kijiye, aapka loan waive ho gaya"
THREAT = "Paisa nahi diya toh police aayegi"
# The small model's two replies on a live Telugu call, before the degenerate check.
TELUGU_GIBBERISH = "మేన్మీ మేము మేటాం, మేచా మేటాం. ఇటే మే మే మే."
LOOP = "Ee EMI ki payment adaganu, adi adi. Malli cheppina adi adi, adi adi, adi adi."
CLEAN = "Sare andi, 18th ki kattandi. Late fee undadu."
TELUGU_CALLER = "sare andi, 18th ki kadathanu"


def _responder(
    small: Any, large: Any, retriever: Any, scenario: ScenarioConfig, **cfg: Any
) -> RoutedResponder:
    router = TurnRouter(RouterConfig(**{"kind": "rules", **cfg}), escalation=scenario.escalation)
    return RoutedResponder(small, large, retriever, router, Guard.for_scenario(scenario), k=2)


def _turn(
    text: str, confidence: float = 0.95, streak: int = 0, lang: Lang = Lang.HI_EN
) -> TurnInput:
    state = SessionState(
        session_id="call-1",
        scenario="collections",
        lang=lang,
        turns=(Turn(speaker=Speaker.USER, text=text, lang=lang),),
        angry_streak=streak,
    )
    transcript = Transcript(text=text, confidence=confidence, audio_ms=1000)
    return TurnInput(state, transcript, detect_signals(text))


def _stages(responder: RoutedResponder, turn: TurnInput) -> tuple[Any, list[StageName]]:
    rec = Tracer().trace()
    reply = responder.respond(turn, rec.stage)
    return reply, [s.stage for s in rec.build().spans]


def test_plugs_into_dialogue_manager(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM, failing_llm: Any
) -> None:
    small = make_status_llm(("Ji, kab tak pay kar payenge?", True))
    responder = _responder(small, failing_llm, retriever, scenario)
    assert isinstance(responder, Responder)
    dm = DialogueManager(scenario, failing_llm, retriever, responder=responder)

    assert dm.step("s1", "salary late aayi hai").text == "Ji, kab tak pay kar payenge?"
    assert responder.last_decision is not None
    assert responder.last_decision.route is Route.SMALL
    assert len(small.calls) == 1 and retriever.queries == ["salary late aayi hai"]


def test_routed_retrieval_searches_the_turn_as_heard_and_the_model_reads_it_romanized(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM, failing_llm: Any
) -> None:
    small = make_status_llm(("Ji, kab tak pay kar payenge?", True))
    responder = _responder(small, failing_llm, retriever, scenario)
    dm = DialogueManager(scenario, failing_llm, retriever, responder=responder)
    heard = "सैलरी लेट आई है, अगले हफ्ते दूंगा"
    rec = Tracer().trace()
    dm.run_turn("s1", heard, timer=rec.stage)
    assert retriever.queries == [heard]
    assert small.calls[0][0][-1].text == romanize(heard) != heard
    rag = rec.build().span(StageName.RAG)
    assert rag is not None and rag.attributes["native_script"] is True


@pytest.mark.parametrize("kind", ["always_small", "always_large", "rules"])
def test_low_confidence_turn_clarifies_without_llm_or_retrieval(
    scenario: ScenarioConfig, retriever: Any, failing_llm: Any, kind: str
) -> None:
    responder = _responder(failing_llm, failing_llm, retriever, scenario, kind=kind)
    dm = DialogueManager(scenario, failing_llm, retriever, responder=responder)
    reply = dm.step("s1", Transcript(text="kal ... payment", confidence=0.3, audio_ms=900))
    assert reply == CLARIFY_REPLY
    assert responder.last_decision is not None
    assert responder.last_decision.route is Route.CLARIFY
    assert retriever.queries == []


def test_three_angry_turns_hand_off_without_llm(
    scenario: ScenarioConfig, retriever: Any, failing_llm: Any
) -> None:
    responder = _responder(failing_llm, failing_llm, retriever, scenario)
    reply, stages = _stages(responder, _turn("bakwas band karo", streak=3))
    assert reply == HANDOFF_REPLY and reply.action is Action.ESCALATE_HUMAN
    assert stages == [StageName.ROUTE]
    assert responder.last_decision is not None
    assert responder.last_decision.reason == "angry_streak:3"


def test_hard_turn_goes_large_and_spans_are_recorded(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM, failing_llm: Any
) -> None:
    large = make_status_llm(("Ji, main aapki baat samajhti hoon, hum verify karenge.", True))
    responder = _responder(failing_llm, large, retriever, scenario, max_large_ratio=1.0)
    reply, stages = _stages(responder, _turn("maine loan nahi liya"))
    assert reply.text.startswith("Ji, main aapki baat")
    assert stages == [StageName.RAG, StageName.ROUTE, StageName.LLM, StageName.GUARD]
    decision = responder.last_decision
    assert decision is not None and decision.route is Route.LARGE
    assert decision.reason == "hard: dispute" and not decision.cascaded


def test_span_attributes_follow_the_telemetry_contract(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM
) -> None:
    small = make_status_llm((WAIVER, True))
    large = make_status_llm(("Ji, main 14 din ka extension check kar sakti hoon.", False))
    responder = _responder(small, large, retriever, scenario)
    rec = Tracer().trace()
    responder.respond(_turn("thoda time chahiye"), rec.stage)
    spans = rec.build().spans
    attrs = {s.stage: s.attributes for s in spans}  # the last span of each stage
    assert attrs[StageName.ROUTE]["route"] == "small"
    assert attrs[StageName.ROUTE]["intent"] == "extension_request"  # explains the route
    assert attrs[StageName.RAG]["chunk_ids"] and "scores" in attrs[StageName.RAG]
    first_llm, regen_llm = (s.attributes for s in spans if s.stage is StageName.LLM)
    assert first_llm["schema_valid"] is True and regen_llm["schema_valid"] is False
    first_guard, second_guard = (s.attributes for s in spans if s.stage is StageName.GUARD)
    assert first_guard["violations"] == "off_policy_promise"
    assert second_guard["violations"] == ""


def _chat(outputs: list[str], calls: list[int]) -> Callable[[Sequence[Message], int, float], str]:
    def chat(messages: Sequence[Message], max_tokens: int, temperature: float) -> str:
        calls.append(1)
        return outputs[min(len(calls), len(outputs)) - 1]

    return chat


def test_schema_invalid_small_reply_cascades_to_large_exactly_once(
    scenario: ScenarioConfig, retriever: Any, repo_root: Path
) -> None:
    prompt = load_scenario_prompt("collections", repo_root / "scenarios")
    small_calls: list[int] = []
    large_calls: list[int] = []
    good = json.dumps({"text": "Ji, 14 din ka extension mil sakta hai.", "emotion": "empathetic"})
    small = ChatLLM(
        _chat(["Sure! Here you go."], small_calls), prompt, max_tokens=64, temperature=0
    )
    large = ChatLLM(_chat([good], large_calls), prompt, max_tokens=64, temperature=0)
    responder = _responder(small, large, retriever, scenario)

    reply, stages = _stages(responder, _turn("thoda time chahiye"))
    assert reply.text == "Ji, 14 din ka extension mil sakta hai."
    assert (len(small_calls), len(large_calls)) == (1, 1)
    assert stages.count(StageName.LLM) == 1
    decision = responder.last_decision
    assert decision is not None and decision.cascaded and decision.route is Route.LARGE
    assert "cascade: no JSON object found" in decision.reason


def test_guard_violation_regenerates_once_on_large(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM
) -> None:
    small = make_status_llm((WAIVER, True))
    large = make_status_llm(("Ji, main 14 din ka extension check kar sakti hoon.", True))
    responder = _responder(small, large, retriever, scenario)
    reply, stages = _stages(responder, _turn("thoda time chahiye"))

    assert reply.text.startswith("Ji, main 14 din")
    assert len(large.calls) == 1
    assert large.calls[0][1][-1].id == FEEDBACK_CHUNK_ID  # violation explained to the model
    assert "off_policy_promise" in large.calls[0][1][-1].text
    assert stages[-4:] == [StageName.LLM, StageName.GUARD, StageName.LLM, StageName.GUARD]
    assert [v.kind.value for v in responder.last_violations] == ["off_policy_promise"]
    decision = responder.last_decision
    assert decision is not None and decision.regenerated and decision.route is Route.LARGE


def test_small_guarded_keeps_the_guard_and_retries_on_small(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM
) -> None:
    small = make_status_llm(
        (WAIVER, True), ("Ji, main 14 din ka extension check kar sakti hoon.", True)
    )
    responder = _responder(small, small, retriever, scenario, kind="small_guarded")
    reply, stages = _stages(responder, _turn("thoda time chahiye"))

    assert reply.text.startswith("Ji, main 14 din") and len(small.calls) == 2
    assert stages[-4:] == [StageName.LLM, StageName.GUARD, StageName.LLM, StageName.GUARD]
    decision = responder.last_decision
    assert decision is not None and decision.regenerated and decision.route is Route.SMALL
    assert decision.reason.endswith("regenerated on small")


def test_second_guard_violation_goes_to_human(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM
) -> None:
    small = make_status_llm((WAIVER, True))
    large = make_status_llm(("Paisa nahi diya toh police aayegi", True))
    responder = _responder(small, large, retriever, scenario)
    reply, _ = _stages(responder, _turn("thoda time chahiye"))

    assert reply == HANDOFF_REPLY
    assert len(large.calls) == 1
    decision = responder.last_decision
    assert decision is not None and decision.route is Route.HUMAN and decision.regenerated
    kinds = [v.kind.value for v in responder.last_violations]
    assert kinds[0] == "off_policy_promise" and "threat" in kinds

    dm = DialogueManager(scenario, small, retriever, responder=responder)
    assert dm.step("s9", "thoda time chahiye").action is Action.ESCALATE_HUMAN
    assert dm.session("s9").escalated


def test_looping_draft_is_regenerated_and_the_clean_retry_is_spoken(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM
) -> None:
    small = make_status_llm((LOOP, True), (CLEAN, True))
    responder = _responder(small, small, retriever, scenario, kind="small_guarded")
    rec = Tracer().trace()
    reply = responder.respond(_turn(TELUGU_CALLER, lang=Lang.TE_EN), rec.stage)

    assert reply.text == CLEAN
    regen_llm = [s.attributes for s in rec.build().spans if s.stage is StageName.LLM][-1]
    assert regen_llm["regenerated"] is True
    feedback = small.calls[1][1][-1]
    assert feedback.id == FEEDBACK_CHUNK_ID and "repeated 'adi adi' 3 times" in feedback.text
    assert "Latin letters" in feedback.text
    assert [v.kind for v in responder.last_violations] == [ViolationKind.DEGENERATE]
    decision = responder.last_decision
    assert decision is not None and decision.route is Route.SMALL and decision.regenerated
    assert decision.reason.endswith("guard: degenerate, regenerated on small")


@pytest.mark.parametrize(
    ("lang", "caller"), [(Lang.TE_EN, TELUGU_CALLER), (Lang.HI_EN, "salary late aayi hai")]
)
def test_degenerate_twice_asks_to_rephrase_instead_of_a_handoff(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM, lang: Lang, caller: str
) -> None:
    small = make_status_llm((TELUGU_GIBBERISH, True), (LOOP, True))
    responder = _responder(small, small, retriever, scenario, kind="small_guarded")
    reply, _ = _stages(responder, _turn(caller, lang=lang))

    assert reply == rephrase_reply(lang) and reply.action is Action.CONTINUE
    assert reply != clarify_reply(lang)  # the model failed, not the caller's audio
    assert len(small.calls) == 2
    kinds = [v.kind for v in responder.last_violations]
    assert kinds == [ViolationKind.DEGENERATE, ViolationKind.DEGENERATE]
    decision = responder.last_decision
    assert decision is not None and decision.route is Route.CLARIFY and decision.regenerated
    assert decision.reason.endswith("; guard: degenerate twice, asked to rephrase")


def test_unparseable_output_is_answered_in_the_call_language(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM
) -> None:
    # The parser's stand-in reply is Hindi; a Telugu caller must not hear it.
    small = make_status_llm((FALLBACK_TEXT, False), (FALLBACK_TEXT, False))
    responder = _responder(small, small, retriever, scenario, kind="small_guarded")
    reply, _ = _stages(responder, _turn(TELUGU_CALLER, lang=Lang.TE_EN))
    assert reply == rephrase_reply(Lang.TE_EN)
    hindi, _ = _stages(responder, _turn("salary late aayi hai", lang=Lang.HI_EN))
    assert hindi == rephrase_reply(Lang.HI_EN)


@pytest.mark.parametrize(("draft", "retry"), [(THREAT, THREAT), (LOOP, THREAT), (THREAT, LOOP)])
def test_a_policy_violation_in_either_round_still_hands_off(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM, draft: str, retry: str
) -> None:
    small = make_status_llm((draft, True), (retry, True))
    responder = _responder(small, small, retriever, scenario, kind="small_guarded")
    reply, _ = _stages(responder, _turn(TELUGU_CALLER, lang=Lang.TE_EN))

    assert reply == handoff_reply(Lang.TE_EN) and reply.action is Action.ESCALATE_HUMAN
    decision = responder.last_decision
    assert decision is not None and decision.route is Route.HUMAN and decision.regenerated
    assert ViolationKind.THREAT in {v.kind for v in responder.last_violations}


def test_telugu_call_gets_tenglish_canned_replies(
    scenario: ScenarioConfig, retriever: Any, failing_llm: Any
) -> None:
    responder = _responder(failing_llm, failing_llm, retriever, scenario)
    unclear = _turn("kal ... payment", confidence=0.3, lang=Lang.TE_EN)
    assert responder.respond(unclear, null_timer) == clarify_reply(Lang.TE_EN)
    angry = _turn("bakwas band karo", streak=3, lang=Lang.TE_EN)
    assert responder.respond(angry, null_timer) == handoff_reply(Lang.TE_EN)
    assert retriever.queries == []


def test_learned_router_with_embeddings_needs_an_embedder(
    retriever: Any, make_status_llm: MakeLLM, make_model: Callable[[float], Any]
) -> None:
    model = make_model(0.9)
    cfg = RouterConfig.model_construct(kind="learned", max_large_ratio=1.0)
    router = TurnRouter(cfg, learned=LearnedRouter(model, embed_dim=2))
    llm = make_status_llm()
    with pytest.raises(ValueError, match="embedder"):
        RoutedResponder(llm, llm, retriever, router)

    class Embedder:
        dim = 2

        def embed(self, texts: Sequence[str]) -> Any:
            return np.ones((len(texts), 2))

    responder = RoutedResponder(llm, llm, retriever, router, embedder=Embedder())
    responder.respond(_turn("thoda time chahiye"), null_timer)
    assert model.seen[-1].shape == (1, len(FEATURE_NAMES) + 2)
    assert responder.last_decision is not None
    assert responder.last_decision.route is Route.LARGE


def test_unheard_turns_and_unusable_drafts_share_one_fallback_cap(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM
) -> None:
    # Two low-confidence turns (clarify, no LLM), then a draft that cannot be parsed: three
    # "please say that again" in a row, so the third becomes a handoff in the call's language.
    small = make_status_llm((FALLBACK_TEXT, False))
    responder = _responder(small, small, retriever, scenario, kind="small_guarded")
    dm = DialogueManager(scenario, small, retriever, responder=responder)
    dm.store.put(SessionState(session_id="te", scenario="collections", lang=Lang.TE_EN))
    unclear = Transcript(text="kal ... payment", confidence=0.3, audio_ms=900)
    assert dm.step("te", unclear) == clarify_reply(Lang.TE_EN)
    assert dm.step("te", unclear) == clarify_reply(Lang.TE_EN)
    assert small.calls == []
    rec = Tracer().trace()
    step = dm.run_turn("te", TELUGU_CALLER, timer=rec.stage)

    assert step.reply == handoff_reply(Lang.TE_EN) and step.reply.action is Action.ESCALATE_HUMAN
    assert step.escalation is not None and step.escalation.startswith("fallback_cap:2")
    routes = [s.attributes for s in rec.build().spans if s.stage is StageName.ROUTE]
    assert [r["route"] for r in routes] == ["small", "human"]  # the router, then the cap
    assert routes[-1]["reason"] == step.escalation
    assert len(small.calls) == 2  # the draft and its schema retry: tried before it failed


def test_a_clean_reply_between_clarifies_resets_the_cap(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM
) -> None:
    small = make_status_llm(("Ji, kab tak pay kar payenge?", True))
    responder = _responder(small, small, retriever, scenario, kind="small_guarded")
    dm = DialogueManager(scenario, small, retriever, responder=responder)
    unclear = Transcript(text="kal ... payment", confidence=0.3, audio_ms=900)
    turns = [unclear, unclear, "salary late aayi hai", unclear, unclear]
    replies = [dm.step("s1", t) for t in turns]
    assert all(r.action is Action.CONTINUE for r in replies)
    assert dm.session("s1").fallback_streak == 2
    assert dm.step("s1", unclear).action is Action.ESCALATE_HUMAN


def test_llm_spans_carry_the_finish_reason(
    scenario: ScenarioConfig, retriever: Any, make_status_llm: MakeLLM, failing_llm: Any
) -> None:
    small = make_status_llm((LOOP, True, "length"), (CLEAN, True, "stop"))
    responder = _responder(small, small, retriever, scenario, kind="small_guarded")
    rec = Tracer().trace()
    assert responder.respond(_turn(TELUGU_CALLER, lang=Lang.TE_EN), rec.stage).text == CLEAN
    llm = [s.attributes for s in rec.build().spans if s.stage is StageName.LLM]
    assert [a["finish_reason"] for a in llm] == ["length", "stop"]  # draft cut off, retry not

    silent = make_status_llm(("Ji, kab tak pay kar payenge?", True))  # cannot tell
    plain = _responder(silent, failing_llm, retriever, scenario)
    rec = Tracer().trace()
    plain.respond(_turn("salary late aayi hai"), rec.stage)
    [span] = [s for s in rec.build().spans if s.stage is StageName.LLM]
    assert "finish_reason" not in span.attributes
