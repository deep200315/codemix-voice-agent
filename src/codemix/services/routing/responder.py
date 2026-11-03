"""The turn router as a dialogue `Responder` (plan.md §6.2-6.3).

Per caller turn: safety rules (HUMAN / CLARIFY need no retrieval or LLM call) -> retrieval ->
route -> the chosen model, with the schema cascade -> policy guard. A guard violation is
regenerated once on LARGE with the violation explained; a second violation hands the call to
a human, unless both drafts were only degenerate (loops, gibberish): a collapsed model is no
reason for a human, so the agent says it did not follow and asks again (route CLARIFY), as it
does when the model's output could not be parsed at all. Canned replies are in the call's
language. Given one model for both slots (`small_guarded`), retries stay SMALL. Each step
records a span (rag / route / llm / guard) through the dialogue timer; an llm span carries
the backend's `finish_reason` ("length" = cut off at max_new_tokens) when it reports one.
`DialogueManager` still applies its escalation rules before, its post-processor after, and
the fallback cap: after `routing.max_consecutive_fallbacks` clarify / rephrase replies in a
row, the next one becomes a human handoff (`escalation.fallback_cap_reason`).
"""

from codemix.components.llm.reply_parser import FALLBACK_TEXT
from codemix.components.llm.status import reply_with_status
from codemix.domain.enums import Route, StageName, ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import RouteDecision, Violation
from codemix.interfaces.embedder import Embedder
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.services.dialogue.canned import clarify_reply, handoff_reply, rephrase_reply
from codemix.services.dialogue.responder import TurnInput
from codemix.services.dialogue.retrieval_query import DEFAULT_K, query_form_attrs
from codemix.services.dialogue.timing import StageTimer
from codemix.services.guard.base import GuardContext
from codemix.services.guard.guard import FEEDBACK_CHUNK_ID, Guard, feedback_chunk
from codemix.services.routing.cascade import run_cascade
from codemix.services.routing.features import extract_features
from codemix.services.routing.turn_router import TurnRouter

_CANNED = {Route.CLARIFY: clarify_reply, Route.HUMAN: handoff_reply}  # by call language


def _scores(chunks: list[Chunk]) -> str:
    return ",".join(f"{c.score:.3f}" if c.score is not None else "-" for c in chunks)


def _kinds(violations: list[Violation]) -> str:
    return ",".join(v.kind.value for v in violations)


class RoutedResponder:
    """`last_decision` / `last_violations` describe the most recent `respond` call."""

    def __init__(
        self,
        small: LLM,
        large: LLM,
        retriever: Retriever,
        router: TurnRouter,
        guard: Guard | None = None,
        *,
        k: int = DEFAULT_K,
        embedder: Embedder | None = None,
    ) -> None:
        if router.learned is not None and router.learned.embed_dim and embedder is None:
            raise ValueError("the learned router was trained with turn embeddings: pass embedder=")
        self.embedder = embedder
        self.small = small
        self.large = large
        # With one model in both slots (small_guarded), retries are not LARGE turns.
        self.retry_route = Route.SMALL if large is small else Route.LARGE
        self.retriever = retriever
        self.router = router
        self.guard = guard
        self.k = k
        self.last_decision: RouteDecision | None = None
        self.last_violations: tuple[Violation, ...] = ()

    def respond(self, turn: TurnInput, timer: StageTimer) -> AgentReply:
        self.last_violations = ()
        decision, chunks = self._route(turn, timer)
        if decision.route in _CANNED:
            self.last_decision = decision
            return _CANNED[decision.route](turn.state.lang)
        reply, decision = self._generate(turn, decision, chunks, timer)
        reply, decision = self._guard(turn, decision, chunks, reply, timer)
        self.last_decision = decision
        return reply

    def _route(self, turn: TurnInput, timer: StageTimer) -> tuple[RouteDecision, list[Chunk]]:
        t = turn
        decision = self.router.override(extract_features(t.transcript, t.signals, t.state))
        chunks: list[Chunk] = []
        if decision is None:
            with timer(StageName.RAG) as span:
                query = t.retrieval_query()  # the caller turn as heard, not romanized
                chunks = self.retriever.search(query, k=self.k)
                for key, value in query_form_attrs(self.retriever, query).items():
                    span.set(key, value)
                span.set("n_chunks", len(chunks))
                span.set("chunk_ids", ",".join(c.id for c in chunks))
                span.set("scores", _scores(chunks))
        with timer(StageName.ROUTE) as span:
            if decision is None:
                features = extract_features(t.transcript, t.signals, t.state, chunks)
                decision = self.router.route(
                    features, call_id=t.state.session_id, embedding=self._embedding(t)
                )
            span.set("route", decision.route.value)
            span.set("reason", decision.reason)
            span.set("router", self.router.cfg.kind)
            if decision.features is not None:
                span.set("intent", decision.features.intent)
                span.set("sentiment", round(decision.features.caller_sentiment, 2))
        return decision, chunks

    def _embedding(self, turn: TurnInput) -> list[float]:
        learned = self.router.learned
        if self.embedder is None or learned is None or not learned.embed_dim:
            return []
        return [float(v) for v in self.embedder.embed([turn.transcript.text])[0]]

    def _generate(
        self, turn: TurnInput, decision: RouteDecision, chunks: list[Chunk], timer: StageTimer
    ) -> tuple[AgentReply, RouteDecision]:
        retries = self.router.cfg.cascade_retries
        with timer(StageName.LLM) as span:
            result = run_cascade(
                decision.route, self.small, self.large, turn.state.turns, chunks, retries=retries
            )
            span.set("model", (self.retry_route if result.cascaded else result.route).value)
            span.set("cascaded", result.cascaded)
            span.set("schema_valid", result.ok)
            if result.error:
                span.set("schema_error", result.error)
            if result.finish_reason:
                span.set("finish_reason", result.finish_reason)
            span.set("emotion", str(result.reply.emotion))
            span.set("action", str(result.reply.action))
        if result.cascaded:
            reason = f"{decision.reason}; cascade: {result.error}"
            update = {"route": self.retry_route, "cascaded": True, "reason": reason}
            decision = decision.model_copy(update=update)
        if not result.ok and result.reply.text == FALLBACK_TEXT:
            return rephrase_reply(turn.state.lang), decision  # the parser's Hindi stand-in
        return result.reply, decision

    def _guard(
        self,
        turn: TurnInput,
        decision: RouteDecision,
        chunks: list[Chunk],
        reply: AgentReply,
        timer: StageTimer,
    ) -> tuple[AgentReply, RouteDecision]:
        if self.guard is None:
            return reply, decision
        ctx = GuardContext(history=turn.state.turns, chunks=chunks)
        first = self._check(reply, ctx, timer)
        if not first:
            return reply, decision
        with timer(StageName.LLM) as span:
            context = [*chunks, feedback_chunk(first)]
            result = reply_with_status(self.large, turn.state.turns, context)
            span.set("model", self.retry_route.value)
            span.set("regenerated", True)
            span.set("schema_valid", result.ok)
            if result.finish_reason:
                span.set("finish_reason", result.finish_reason)
        cites = tuple(c for c in result.reply.citations if c != FEEDBACK_CHUNK_ID)
        retry = result.reply.model_copy(update={"citations": cites})
        second = self._check(retry, ctx, timer)
        self.last_violations = (*first, *second)
        if second:
            if all(v.kind is ViolationKind.DEGENERATE for v in self.last_violations):
                reason = f"{decision.reason}; guard: degenerate twice, asked to rephrase"
                update = {"route": Route.CLARIFY, "regenerated": True, "reason": reason}
                return rephrase_reply(turn.state.lang), decision.model_copy(update=update)
            reason = f"{decision.reason}; guard: {_kinds(first)} then {_kinds(second)}"
            update = {"route": Route.HUMAN, "regenerated": True, "reason": reason}
            return handoff_reply(turn.state.lang), decision.model_copy(update=update)
        retried_on = self.retry_route.value
        reason = f"{decision.reason}; guard: {_kinds(first)}, regenerated on {retried_on}"
        update = {"route": self.retry_route, "regenerated": True, "reason": reason}
        return retry, decision.model_copy(update=update)

    def _check(self, reply: AgentReply, ctx: GuardContext, timer: StageTimer) -> list[Violation]:
        assert self.guard is not None
        with timer(StageName.GUARD) as span:
            violations = self.guard.check(reply, ctx)
            span.set("n_violations", len(violations))
            span.set("violations", _kinds(violations))  # "" when the reply passed
        return violations
