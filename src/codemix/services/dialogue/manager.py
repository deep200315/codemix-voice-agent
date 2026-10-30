"""Dialogue manager: one caller turn in, one policy-checked agent reply out (Task 8)."""

from dataclasses import dataclass

from codemix.config.scenario import ScenarioConfig
from codemix.domain.dialogue import SessionState, Turn
from codemix.domain.enums import Action, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.services.dialogue.canned import handoff_reply
from codemix.services.dialogue.escalation import (
    escalation_reason,
    next_angry_streak,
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
    stays on the `Transcript` for logs and the console.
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
    ) -> None:
        self.scenario = scenario
        self.store: SessionStore = store if store is not None else InMemorySessionStore()
        self.responder: Responder = responder or RagLLMResponder(llm, retriever, k=k)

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
        # model answer in gibberish. The transcript as heard stays on the pipeline record.
        model_text = romanize(transcript.text)
        if model_text != transcript.text:
            transcript = transcript.model_copy(update={"text": model_text})
        user_turn = Turn(
            speaker=Speaker.USER, text=model_text, lang=state.lang, sentiment=signals.sentiment
        )
        state = state.with_turn(user_turn).model_copy(
            update={"angry_streak": next_angry_streak(state.angry_streak, signals)}
        )

        reason = escalation_reason(state, signals, self.scenario.escalation)
        if reason is not None:
            reply = handoff_reply(state.lang)
        else:
            raw = self.responder.respond(TurnInput(state, transcript, signals), timer)
            reply = postprocess_reply(raw, signals, self.scenario)

        agent_turn = Turn(
            speaker=Speaker.AGENT,
            text=reply.text,
            emotion=reply.emotion,
            action=reply.action,
            lang=state.lang,
        )
        escalated = state.escalated or reply.action is Action.ESCALATE_HUMAN
        self.store.put(state.with_turn(agent_turn).model_copy(update={"escalated": escalated}))
        return DialogueStep(reply, signals, reason)
