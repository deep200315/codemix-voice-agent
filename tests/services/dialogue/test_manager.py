from collections.abc import Callable
from typing import Any

from codemix.domain.dialogue import SessionState
from codemix.domain.enums import Action, Emotion, Lang, Route, Speaker, StageName
from codemix.domain.reply import AgentReply
from codemix.services.dialogue.canned import clarify_reply, handoff_reply, rephrase_reply
from codemix.services.dialogue.manager import DialogueManager
from codemix.services.dialogue.responder import TurnInput
from codemix.services.dialogue.timing import StageTimer
from codemix.services.pipeline.tracer import Tracer

MakeLLM = Callable[..., Any]
MakeManager = Callable[[Any], DialogueManager]


def test_three_consecutive_angry_turns_escalate_to_human(
    make_llm: MakeLLM, make_manager: MakeManager
) -> None:
    llm = make_llm()
    dm = make_manager(llm)
    first = dm.step("s1", "kya bakwas hai")
    second = dm.step("s1", "aap pagal ho kya")
    third = dm.step("s1", "mera dimag kharab mat karo")
    assert first.action is Action.CONTINUE
    assert second.action is Action.CONTINUE
    assert third.action is Action.ESCALATE_HUMAN
    assert len(llm.calls) == 2  # the handoff turn never reaches the LLM
    assert dm.session("s1").escalated


def test_calm_turn_resets_the_angry_streak(make_llm: MakeLLM, make_manager: MakeManager) -> None:
    dm = make_manager(make_llm())
    for text in ("bakwas", "pagal ho kya", "theek hai ji", "bakwas", "pagal"):
        reply = dm.step("s1", text)
    assert reply.action is Action.CONTINUE
    assert dm.session("s1").angry_streak == 2


def test_already_paid_never_firm_even_if_llm_says_so(
    make_llm: MakeLLM, make_manager: MakeManager
) -> None:
    dm = make_manager(make_llm(emotion=Emotion.FIRM))
    assert dm.step("s1", "मैंने पहले ही भर दिया है").emotion is Emotion.EMPATHETIC
    assert dm.step("s2", "maine already pay kar diya").emotion is Emotion.EMPATHETIC
    assert dm.step("s3", "kab tak dena hai?").emotion is Emotion.FIRM


def test_legal_threat_hands_off_without_llm(make_llm: MakeLLM, make_manager: MakeManager) -> None:
    llm = make_llm()
    dm = make_manager(llm)
    assert dm.step("s1", "main court jaunga").action is Action.ESCALATE_HUMAN
    assert llm.calls == []
    assert dm.step("s1", "theek hai").action is Action.ESCALATE_HUMAN  # stays with a human


def test_records_turns_and_passes_history_and_context(
    make_llm: MakeLLM, make_manager: MakeManager, retriever: Any
) -> None:
    llm = make_llm(text="Kab tak pay kar payenge?")
    dm = make_manager(llm)
    dm.step("s1", "salary late aayi hai")
    dm.step("s1", "next week tak pay kar dunga")
    state = dm.session("s1")
    assert [t.speaker for t in state.turns] == [Speaker.USER, Speaker.AGENT] * 2
    assert state.turns[1].text == "Kab tak pay kar payenge?"
    history, context = llm.calls[-1]
    assert len(history) == 3 and history[-1].text == "next week tak pay kar dunga"
    assert [c.id for c in context] == ["policy-1"]
    # The query is the agent turn being answered plus the caller's reply (retrieval_query).
    assert retriever.queries[-1] == "Kab tak pay kar payenge? next week tak pay kar dunga"
    assert dm.session("other").turns == ()


def test_responder_seam_replaces_rag_and_llm(
    make_llm: MakeLLM, scenario: Any, retriever: Any
) -> None:
    seen: list[TurnInput] = []

    class Router:
        def respond(self, turn: TurnInput, timer: StageTimer) -> AgentReply:
            seen.append(turn)
            return AgentReply(text="Routed.", emotion=Emotion.FIRM)

    llm = make_llm()
    dm = DialogueManager(scenario, llm, retriever, responder=Router())
    reply = dm.step("s1", "pay kar diya")
    assert reply.text == "Routed." and reply.emotion is Emotion.EMPATHETIC  # still post-processed
    assert seen[0].signals.intent == "already_paid" and seen[0].state.turn_index == 1
    assert llm.calls == [] and retriever.queries == []


def test_native_script_transcripts_reach_the_model_and_the_history_romanized(
    make_llm: MakeLLM, make_manager: MakeManager
) -> None:
    llm = make_llm()
    dm = make_manager(llm)
    dm.step("te", "హాయండి నా పేరు తనుష, నాకు పేమెంట్ pending లో ఉంది")
    dm.step("hi", "मैंने पहले ही भर दिया है")
    dm.step("en", "salary late aayi hai, 18th ko pay karunga")
    seen = [calls[0][-1].text for calls in llm.calls]
    assert seen == [
        "haayandi naa peru tanusha, naaku payment pending lo undi",
        "mainne pahle hi bhar diya hai",
        "salary late aayi hai, 18th ko pay karunga",  # Latin input is left alone
    ]
    assert dm.session("te").turns[0].text == seen[0]


def test_the_responder_gets_the_model_view_and_signals_from_the_heard_text(
    make_llm: MakeLLM, scenario: Any, retriever: Any
) -> None:
    seen: list[TurnInput] = []

    class Router:
        def respond(self, turn: TurnInput, timer: StageTimer) -> AgentReply:
            seen.append(turn)
            return AgentReply(text="Routed.", emotion=Emotion.NEUTRAL)

    dm = DialogueManager(scenario, make_llm(), retriever, responder=Router())
    dm.step("hi", "मैंने पहले ही भर दिया है")
    turn = seen[0]
    assert turn.transcript.text == "mainne pahle hi bhar diya hai"  # what the model reads
    assert turn.state.turns[-1].text == turn.transcript.text  # so features see one turn, not two
    assert turn.signals.intent == "already_paid"  # detected on the Devanagari as heard


def test_the_llm_reads_romanized_text_while_retrieval_searches_the_turn_as_heard(
    make_llm: MakeLLM, make_manager: MakeManager, retriever: Any
) -> None:
    llm = make_llm(text="EMI eppudu kadataru?")
    dm = make_manager(llm)
    dm.step("te", "హాయండి")
    dm.step("te", "నాకు పేమెంట్ pending లో ఉంది")
    history, _context = llm.calls[-1]
    assert history[-1].text == "naaku payment pending lo undi"  # the model: romanized
    # Retrieval: the agent turn answered plus the caller's turn as Whisper wrote it.
    assert retriever.queries == ["హాయండి", "EMI eppudu kadataru? నాకు పేమెంట్ pending లో ఉంది"]
    assert dm.session("te").turns[-2].text == "naaku payment pending lo undi"  # history too


class Scripted:
    """A responder that answers each turn with the next queued reply (by call language)."""

    def __init__(self, *replies: Callable[[Lang], AgentReply]) -> None:
        self.replies = list(replies)

    def respond(self, turn: TurnInput, timer: StageTimer) -> AgentReply:
        return self.replies.pop(0)(turn.state.lang)


def _model(lang: Lang) -> AgentReply:
    return AgentReply(text="Ji, kab tak pay kar payenge?")


class NoLLM:
    def reply(self, history: Any, context: Any) -> AgentReply:
        raise AssertionError("the scripted responder answers every turn")


def _scripted(scenario: Any, retriever: Any, *replies: Any, **kw: Any) -> DialogueManager:
    return DialogueManager(scenario, NoLLM(), retriever, responder=Scripted(*replies), **kw)


def test_fallback_streak_counts_rephrase_and_clarify_and_resets_on_a_model_reply(
    scenario: Any, retriever: Any
) -> None:
    dm = _scripted(scenario, retriever, rephrase_reply, clarify_reply, _model, rephrase_reply)
    streaks = []
    for text in ("hmm", "kya", "kal pay karunga", "aur?"):
        dm.step("s1", text)
        streaks.append(dm.session("s1").fallback_streak)
    assert streaks == [1, 2, 0, 1]
    assert not dm.session("s1").escalated


def test_one_fallback_past_the_cap_hands_off_in_the_call_language(
    scenario: Any, retriever: Any
) -> None:
    dm = _scripted(scenario, retriever, rephrase_reply, rephrase_reply, rephrase_reply)
    dm.store.put(SessionState(session_id="te", scenario="collections", lang=Lang.TE_EN))
    rec = Tracer().trace()
    replies = [dm.run_turn("te", text, timer=rec.stage) for text in ("aa", "ee", "oo")]
    assert [s.reply for s in replies[:2]] == [rephrase_reply(Lang.TE_EN)] * 2
    third = replies[2]
    assert third.reply == handoff_reply(Lang.TE_EN) != handoff_reply(Lang.HI_EN)
    assert third.reply.action is Action.ESCALATE_HUMAN
    assert third.escalation is not None and third.escalation.startswith("fallback_cap:2")
    [route] = [s for s in rec.build().spans if s.stage is StageName.ROUTE]
    assert route.attributes == {"route": Route.HUMAN.value, "reason": third.escalation}
    state = dm.session("te")
    assert state.escalated and state.fallback_streak == 0
    assert state.turns[-1].text == third.reply.text  # the handoff is what the history keeps


def test_fallback_streaks_are_per_session(scenario: Any, retriever: Any) -> None:
    dm = _scripted(scenario, retriever, *[rephrase_reply] * 5)
    dm.step("a", "hmm")
    dm.step("a", "hmm")
    dm.step("b", "hmm")  # b's first fallback, a's streak untouched
    assert (dm.session("a").fallback_streak, dm.session("b").fallback_streak) == (2, 1)
    assert dm.step("b", "hmm") == rephrase_reply(Lang.HI_EN)
    assert dm.step("a", "hmm").action is Action.ESCALATE_HUMAN


def test_silence_counts_toward_the_cap_without_entering_the_history(
    scenario: Any, retriever: Any
) -> None:
    dm = _scripted(scenario, retriever, rephrase_reply)
    assert dm.no_speech("s1") == clarify_reply(Lang.HI_EN)
    assert dm.no_speech("s1") == clarify_reply(Lang.HI_EN)
    assert dm.session("s1").turns == () and dm.session("s1").fallback_streak == 2
    step = dm.run_turn("s1", "ghrr")  # garbage the model cannot answer: the third in a row
    assert step.reply == handoff_reply(Lang.HI_EN) and step.escalation is not None
    assert dm.no_speech("s2") == clarify_reply(Lang.HI_EN)  # another call starts at zero


def test_silence_past_the_cap_hands_off(scenario: Any, retriever: Any) -> None:
    dm = _scripted(scenario, retriever, rephrase_reply, _model)
    dm.step("s1", "hmm")
    dm.no_speech("s1")
    rec = Tracer().trace()
    assert dm.no_speech("s1", timer=rec.stage) == handoff_reply(Lang.HI_EN)
    assert [s.attributes["route"] for s in rec.build().spans] == [Route.HUMAN.value]
    assert dm.session("s1").escalated


def test_the_cap_can_be_raised_or_turned_off(scenario: Any, retriever: Any) -> None:
    off = _scripted(scenario, retriever, *[rephrase_reply] * 6, max_fallbacks=None)
    assert all(off.step("s", "hmm") == rephrase_reply(Lang.HI_EN) for _ in range(6))
    three = _scripted(scenario, retriever, *[rephrase_reply] * 4, max_fallbacks=3)
    actions = [three.step("s", "hmm").action for _ in range(4)]
    assert actions == [Action.CONTINUE] * 3 + [Action.ESCALATE_HUMAN]
