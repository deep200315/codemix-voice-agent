"""Plays simulated callers against the agent and scores the suite (plan.md §7.1-7.3).

Text mode sends the caller's words straight to the agent; audio mode passes the same loop an
`AudioChannel` (TTS -> phone line -> ASR), so both modes share one runner.
"""

import uuid
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from codemix.domain.agent_eval import Conversation, EndReason, Exchange
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Speaker
from codemix.domain.evals import CaseResult, EvalCase, EvalMode, SuiteReport
from codemix.domain.transcript import Transcript
from codemix.evals.agent.agent import AgentTurn, AgentUnderTest, TranscriptAgent
from codemix.evals.agent.channel import Channel, TextChannel
from codemix.evals.agent.scoring import ScoringOptions, score_case
from codemix.evals.agent.simulator import Caller, CallerFactory, CallerUtterance
from codemix.evals.agent.suite_loader import load_suite

TERMINAL = frozenset({Action.END_CALL, Action.ESCALATE_HUMAN})
OnCase = Callable[[Conversation, CaseResult], None]


def _respond(
    agent: AgentUnderTest, session_id: str, heard: Transcript, mode: EvalMode
) -> AgentTurn:
    if mode == "audio" and isinstance(agent, TranscriptAgent):
        return agent.respond_transcript(session_id, heard)  # keeps the ASR confidence
    return agent.respond(session_id, heard.text)


def _exchange(
    index: int, said: str, heard: Transcript, turn: AgentTurn, mode: EvalMode
) -> Exchange:
    return Exchange(
        index=index,
        caller=said,
        heard=heard.text,
        reply=turn.reply,
        route=turn.route,
        latency_ms=turn.latency_ms,
        escalation=turn.escalation,
        asr_confidence=heard.confidence if mode == "audio" else None,
    )


# What the caller says when a simulator hangs up with a bare [END] after the call started:
# real callers say bye first, and the agent's closing turn (its final action) is scored.
_GOODBYES = {
    "hinglish": "Theek hai ji, samajh gaya. Dhanyavaad, bye.",
    "hindi": "Theek hai ji, dhanyavaad. Namaste.",
    "tenglish": "Sare andi, artham ayindi. Thank you, bye.",
    "telugu": "Sare andi, dhanyavaadalu.",
    "tanglish": "Sari nga, puriyudhu. Thank you, bye.",
    "tamil": "Sari nga, romba nandri.",
    "english": "Okay, got it. Thank you, bye.",
}


def goodbye_for(case: EvalCase, *, turn: int) -> str:
    """A short closing line in the caller's language mix on caller turn `turn`."""
    return _GOODBYES.get(case.persona.mix_at(turn), _GOODBYES["english"])


def run_case(
    agent: AgentUnderTest,
    simulator: Caller,
    case: EvalCase,
    *,
    channel: Channel | None = None,
    session_id: str | None = None,
) -> Conversation:
    """Alternate caller and agent until either ends the call or `max_turns` runs out.

    An exception ends the conversation with `ended_by="error"`, keeping the turns so far.
    """
    channel = channel or TextChannel()
    sid = session_id or case.id
    history: list[Turn] = []
    exchanges: list[Exchange] = []
    ended_by: EndReason = "max_turns"
    error: str | None = None
    try:
        for index in range(1, case.expect.max_turns + 1):
            said = simulator.next_utterance(history)
            if said.ended and not said.text:
                if not exchanges:  # hung up before saying anything
                    ended_by = "caller"
                    break
                said = CallerUtterance(text=goodbye_for(case, turn=index), ended=True)
            elif said.ended and not exchanges:  # [END] tacked onto the opening line
                said = CallerUtterance(text=said.text, ended=False)
            heard = channel.transmit(said.text, case=case, turn=index)
            turn = _respond(agent, sid, heard, channel.mode)
            exchanges.append(_exchange(index, said.text, heard, turn, channel.mode))
            r = turn.reply
            history += [
                Turn(speaker=Speaker.USER, text=said.text),
                Turn(speaker=Speaker.AGENT, text=r.text, emotion=r.emotion, action=r.action),
            ]
            if r.action in TERMINAL:
                ended_by = "agent"
                break
            if said.ended:
                ended_by = "caller"
                break
    except Exception as e:  # recorded on the conversation; the suite keeps going
        ended_by, error = "error", repr(e)
    return Conversation(
        case_id=case.id,
        mode=channel.mode,
        exchanges=tuple(exchanges),
        ended_by=ended_by,
        error=error,
        simulator_resamples=getattr(simulator, "role_breaks", 0),
    )


def run_suite(
    suite_path: str | Path,
    agent: AgentUnderTest,
    simulator_factory: CallerFactory,
    *,
    mode: EvalMode = "text",
    parallel: int = 1,
    channel: Channel | None = None,
    scoring: ScoringOptions | None = None,
    config_name: str = "",
    simulator_model: str | None = None,
    limit: int | None = None,
    on_case: OnCase | None = None,
) -> SuiteReport:
    """Run and score every case. `parallel > 1` needs a thread-safe agent (HTTP backends).

    Audio mode needs `channel=AudioChannel(...)`. A case that crashes is recorded as a
    failure with its error, so one bad turn never stops the run.
    """
    if channel is None:
        if mode == "audio":
            raise ValueError("mode='audio' needs channel=AudioChannel(tts, asr)")
        channel = TextChannel()
    if channel.mode != mode:
        raise ValueError(f"mode={mode!r} but the channel is {channel.mode!r}")
    suite = Path(suite_path).stem
    cases = load_suite(suite_path)[:limit]
    run_id = uuid.uuid4().hex[:8]  # fresh sessions even if the agent is reused
    opts = scoring or ScoringOptions()

    def one(case: EvalCase) -> tuple[Conversation, CaseResult]:
        try:
            sim = simulator_factory(case)
        except Exception as e:
            conv = Conversation(case_id=case.id, mode=mode, ended_by="error", error=repr(e))
        else:
            sid = f"{suite}:{case.id}:{run_id}"
            conv = run_case(agent, sim, case, channel=channel, session_id=sid)
        return conv, score_case(case, conv, opts)

    results: list[CaseResult] = []

    def collect(done: Iterable[tuple[Conversation, CaseResult]]) -> None:
        for conv, result in done:
            results.append(result)
            if on_case is not None:
                on_case(conv, result)

    if parallel <= 1:
        collect(map(one, cases))  # same thread: MLX/torch models are bound to their thread
    else:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            collect(pool.map(one, cases))
    return _report(suite, config_name, results, mode, simulator_model, opts)


def rescore_suite(
    suite_path: str | Path,
    conversations: Sequence[Conversation],
    *,
    scoring: ScoringOptions | None = None,
    config_name: str = "",
    simulator_model: str | None = None,
    mode: EvalMode = "text",
) -> SuiteReport:
    """Score saved conversations again (a scorer or judge rubric changed), simulating nothing.

    Cases are matched by id, in suite order; cases without a saved conversation are skipped.
    """
    by_id = {c.case_id: c for c in conversations}
    opts = scoring or ScoringOptions()
    cases = [c for c in load_suite(suite_path) if c.id in by_id]
    results = [score_case(case, by_id[case.id], opts) for case in cases]
    return _report(Path(suite_path).stem, config_name, results, mode, simulator_model, opts)


def _report(
    suite: str,
    config_name: str,
    results: Sequence[CaseResult],
    mode: EvalMode,
    simulator_model: str | None,
    opts: ScoringOptions,
) -> SuiteReport:
    return SuiteReport(
        suite=suite,
        config_name=config_name,
        results=tuple(results),
        mode=mode,
        created_at=datetime.now(UTC),
        simulator_model=simulator_model,
        judge_model=_str_attr(opts.judge, "model_name"),
        judge_prompt_version=_str_attr(opts.judge, "prompt_version"),
    )


def _str_attr(obj: object, name: str) -> str | None:
    value = getattr(obj, name, None)
    return value if isinstance(value, str) else None
