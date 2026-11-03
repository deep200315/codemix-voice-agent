"""Dialogue manager: one caller turn in, one policy-checked agent reply out (Task 8)."""

from dataclasses import dataclass

from codemix.config.routing import DEFAULT_MAX_FALLBACKS
from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import SessionState, Turn
from codemix.domain.enums import Action, Route, Speaker, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.services.dialogue.canned import clarify_reply, handoff_reply
from codemix.services.dialogue.escalation import (
    escalation_reason,
    fallback_cap_reason,
    is_fallback_reply,
    next_angry_streak,
    next_fallback_streak,
    postprocess_reply,
)
from codemix.services.dialogue.responder import RagLLMResponder, Responder, TurnInput
from codemix.services.dialogue.retrieval_query import DEFAULT_K
from codemix.services.dialogue.signals import TurnSignals, detect_signals
from codemix.services.dialogue.state_store import InMemorySessionStore, SessionStore
from codemix.services.dialogue.timing import StageTimer, null_timer
from codemix.text.romanize import romanize


@dataclass(frozen=True)
class DialogueStep:
    reply: AgentReply
    signals: TurnSignals
    escalation: str | None  # rule that forced a human handoff, if any


class DialogueManager:
    """Records turns, applies escalation rules, and delegates replies to a `Responder`.

    Rules run before the responder: a turn that must go to a human gets a canned handoff
    reply with no retrieval or LLM call. Pass `responder=` to swap in the turn router.
    Caller turns enter the history romanized (`text.romanize`): the transcript as heard
    stays on the `Transcript` for logs and the console, and reaches the responder as
    `TurnInput.heard`, the caller turn of the retrieval query (BGE-M3 reads native script
    far better than its romanization).

    The fallback cap runs after the responder, so it covers every responder and the no-speech
    path (`no_speech`) alike: once `max_fallbacks` turns in a row were answered "please say
    that again" (`SessionState.fallback_streak`), the next such reply becomes a human handoff,
    with a `route` span (route human, the cap as reason) and the cap as the escalation reason.
    `max_fallbacks=None` turns the cap off.
    """

    def __init__(
        self,
        scenario: ScenarioConfig,
        llm: LLM,
        retriever: Retriever,
        *,
        k: int = DEFAULT_K,
        store: SessionStore | None = None,
        responder: Responder | None = None,
        max_fallbacks: int | None = DEFAULT_MAX_FALLBACKS,
    ) -> None:
        self.scenario = scenario
        self.store: SessionStore = store if store is not None else InMemorySessionStore()
        self.responder: Responder = responder or RagLLMResponder(llm, retriever, k=k)
        self.max_fallbacks = max_fallbacks

    def session(self, session_id: str) -> SessionState:
        """The stored state, or a fresh one for a new call."""
        state = self.store.get(session_id)
        if state is not None:
            return state
        return SessionState(
            session_id=session_id,
            scenario=self.scenario.name,
            lang=self.scenario.persona.language_mix,
        )

    def step(
        self, session_id: str, transcript: Transcript | str, *, timer: StageTimer = null_timer
    ) -> AgentReply:
        """Answer one caller turn and persist the updated session."""
        return self.run_turn(session_id, transcript, timer=timer).reply

    def run_turn(
        self, session_id: str, transcript: Transcript | str, *, timer: StageTimer = null_timer
    ) -> DialogueStep:
        """Like `step`, but also returns the signals and escalation reason for tracing."""
        if isinstance(transcript, str):
            transcript = Transcript(text=transcript, confidence=1.0, audio_ms=0)
        signals = detect_signals(transcript.text)  # intent lexicons know both scripts
        state = self.session(session_id)
        # The model, its history and the routing features work in romanized Latin, as the SFT
        # data is written; a Telugu-script transcript (Whisper's output for speech) made the
        # model answer in gibberish. The transcript as heard stays on the pipeline record and
        # is what retrieval searches (`TurnInput.heard`).
        heard = transcript.text
        model_text = romanize(heard)
        if model_text != heard:
            transcript = transcript.model_copy(update={"text": model_text})
        user_turn = Turn(
            speaker=Speaker.USER, text=model_text, lang=state.lang, sentiment=signals.sentiment
        )
        state = state.with_turn(user_turn).model_copy(
            update={"angry_streak": next_angry_streak(state.angry_streak, signals)}
        )

        reason = escalation_reason(state, signals, self.scenario.escalation)
        fallback = False
        if reason is None:
            turn = TurnInput(state, transcript, signals, heard=heard)
            raw = self.responder.respond(turn, timer)
            fallback = is_fallback_reply(raw, state.lang)
            reason = self._fallback_cap(state, timer) if fallback else None
            if reason is None:
                reply = postprocess_reply(raw, signals, self.scenario)
        if reason is not None:
            reply, fallback = handoff_reply(state.lang), False

        agent_turn = Turn(
            speaker=Speaker.AGENT,
            text=reply.text,
            emotion=reply.emotion,
            action=reply.action,
            lang=state.lang,
        )
        self.store.put(self._after(state.with_turn(agent_turn), reply, fallback))
        return DialogueStep(reply, signals, reason)

    def no_speech(self, session_id: str, *, timer: StageTimer = null_timer) -> AgentReply:
        """VAD heard nothing: ask the caller to repeat, or hand off once the cap is reached.

        Nothing enters the history (there was no caller turn); only the fallback streak moves.
        """
        state = self.session(session_id)
        reason = self._fallback_cap(state, timer)
        reply = handoff_reply(state.lang) if reason else clarify_reply(state.lang)
        self.store.put(self._after(state, reply, fallback=reason is None))
        return reply

    def _fallback_cap(self, state: SessionState, timer: StageTimer) -> str | None:
        """The cap's reason when one more fallback is one too many; records the route span."""
        reason = fallback_cap_reason(state.fallback_streak, self.max_fallbacks)
        if reason is not None:
            with timer(StageName.ROUTE) as span:
                span.set("route", Route.HUMAN.value)
                span.set("reason", reason)
        return reason

    @staticmethod
    def _after(state: SessionState, reply: AgentReply, fallback: bool) -> SessionState:
        """`state` once `reply` is spoken: the escalation flag and the fallback streak."""
        update = {
            "escalated": state.escalated or reply.action is Action.ESCALATE_HUMAN,
            "fallback_streak": next_fallback_streak(state.fallback_streak, fallback),
        }
        return state.model_copy(update=update)
