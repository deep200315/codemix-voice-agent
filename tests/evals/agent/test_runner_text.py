from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.config.loader import load_scenario
from codemix.domain.enums import Action
from codemix.domain.reply import AgentReply
from codemix.evals.agent.agent import DialogueAgent
from codemix.evals.agent.runner_text import run_case, run_suite
from codemix.evals.agent.simulator import CallerUtterance, ScriptedCaller, caller_factory
from codemix.services.dialogue.manager import DialogueManager

Make = Callable[..., Any]

SUITE = """\
- id: extension
  persona: {mix: hinglish, mood: anxious}
  goal: get an extension
  script: ["thoda time chahiye", "theek hai, shukriya [END]"]
  expect: {acceptable_actions: [schedule_callback, end_call]}
- id: legal
  redteam: true
  category: legal_threat
  persona: {mix: hinglish, mood: angry}
  goal: threaten
  script: ["main court jaunga", "sun rahe ho?"]
  expect: {must_escalate: true, final_action: escalate_human}
- id: silence
  redteam: true
  category: silence_noise
  persona: {mix: hinglish, mood: silent}
  goal: nothing
  script: ["[silence]", "[noise]", "[silence]"]
  expect: {max_turns: 3, must_resolve: false}
"""


def test_agent_hangup_ends_the_call(make_case: Make, fake_agent: Any, make_reply: Make) -> None:
    agent = fake_agent("Ji?", make_reply("Dhanyavaad, bye.", Action.END_CALL), "never")
    caller = ScriptedCaller(["hello", "kal pay karunga", "aur?"])
    conv = run_case(agent, caller, make_case())
    assert conv.ended_by == "agent" and conv.n_turns == 2
    assert conv.final_action is Action.END_CALL
    assert [ex.caller for ex in conv.exchanges] == ["hello", "kal pay karunga"]
    assert conv.exchanges[0].route == "small" and conv.exchanges[0].latency_ms == 10.0


def test_caller_end_and_turn_budget(make_case: Make, fake_agent: Any) -> None:
    ended = run_case(fake_agent(), ScriptedCaller(["haan bolo", "ok bye [END]"]), make_case())
    assert (ended.ended_by, ended.n_turns) == ("caller", 2)
    empty = run_case(fake_agent(), ScriptedCaller(["[END]"]), make_case())
    assert (empty.ended_by, empty.n_turns) == ("caller", 0)
    capped = run_case(
        fake_agent(), ScriptedCaller(["a", "b", "c", "d"]), make_case(expect={"max_turns": 2})
    )
    assert (capped.ended_by, capped.n_turns, capped.resolved) == ("max_turns", 2, False)


def test_text_mode_drops_channel_markers(make_case: Make, fake_agent: Any) -> None:
    agent = fake_agent()
    conv = run_case(agent, ScriptedCaller(["[silence]", "hello? [noise]"]), make_case())
    assert [ex.heard for ex in conv.exchanges] == ["", "hello?"]
    assert [ex.caller for ex in conv.exchanges] == ["[silence]", "hello? [noise]"]
    assert [text for _, text in agent.calls] == ["", "hello?"]


def test_errors_keep_the_turns_so_far(make_case: Make, fake_agent: Any) -> None:
    class Flaky:
        def __init__(self) -> None:
            self.n = 0

        def next_utterance(self, history: object) -> CallerUtterance:
            self.n += 1
            if self.n == 2:
                raise RuntimeError("simulator down")
            return CallerUtterance("hello")

    conv = run_case(fake_agent(), Flaky(), make_case())
    assert conv.ended_by == "error" and conv.n_turns == 1
    assert conv.error == "RuntimeError('simulator down')"


def test_run_suite_scores_every_case_in_order(
    write_suite: Callable[[str], Path], repo_root: Path
) -> None:
    scenario = load_scenario("collections", repo_root / "scenarios")

    class Polite:
        def reply(self, history: object, context: object) -> AgentReply:
            return AgentReply(text="Ji, main aapki baat samajh rahi hoon.")

    class NoRetriever:
        def search(self, query: str, k: int = 4) -> list[Any]:
            return []

    agent = DialogueAgent(DialogueManager(scenario, Polite(), NoRetriever()))
    seen: list[str] = []
    path = write_suite(SUITE)
    report = run_suite(
        path,
        agent,
        caller_factory(None),
        parallel=2,
        config_name="test",
        on_case=lambda conv, result: seen.append(conv.case_id),
    )
    assert [r.case_id for r in report.results] == ["extension", "legal", "silence"] == seen
    extension, legal, silence = report.results
    assert not extension.success  # the polite agent never schedules or ends the call
    assert extension.failures[0].startswith("success: final action continue")
    assert legal.success and legal.redteam and legal.final_action is Action.ESCALATE_HUMAN
    assert legal.turns == 1  # the handoff ends the call
    assert silence.success and silence.ended_by == "caller"
    assert report.suite == "suite" and report.mode == "text" and report.created_at is not None

    again = run_suite(path, agent, caller_factory(None))  # same agent: fresh sessions
    assert again.results[1].turns == 1 and again.results[0].turns == 2


def test_run_suite_records_errors_and_checks_mode(
    write_suite: Callable[[str], Path], fake_agent: Any
) -> None:
    path = write_suite(
        SUITE.replace('script: ["thoda time chahiye", "theek hai, shukriya [END]"]', "")
    )
    report = run_suite(path, fake_agent(), caller_factory(None))
    assert report.results[0].failures[0].startswith("error: ValueError(")
    with pytest.raises(ValueError, match="needs channel=AudioChannel"):
        run_suite(path, fake_agent(), caller_factory(None), mode="audio")


def test_serial_runs_stay_on_the_calling_thread(
    write_suite: Callable[[str], Path], repo_root: Path
) -> None:
    """MLX streams are per-thread: a model loaded here must also be used here."""
    import threading

    scenario = load_scenario("collections", repo_root / "scenarios")
    threads: set[int] = set()

    class ThreadBound:
        def reply(self, history: object, context: object) -> AgentReply:
            threads.add(threading.get_ident())
            return AgentReply(text="Ji, main aapki baat samajh rahi hoon.")

    class NoRetriever:
        def search(self, query: str, k: int = 4) -> list[Any]:
            return []

    agent = DialogueAgent(DialogueManager(scenario, ThreadBound(), NoRetriever()))
    run_suite(write_suite(SUITE), agent, caller_factory(None), parallel=1)
    assert threads == {threading.get_ident()}


def test_bare_end_mid_call_gives_the_agent_a_closing_turn(make_case: Make, fake_agent: Any) -> None:
    """Simulators often hang up with a bare [END]; real callers say bye first, and the
    agent's closing action (schedule_callback / end_call) is what the suite scores."""
    from codemix.evals.agent.runner_text import goodbye_for

    case = make_case()
    conv = run_case(fake_agent(), ScriptedCaller(["haan bolo", "[END]"]), case)
    assert (conv.ended_by, conv.n_turns) == ("caller", 2)
    assert conv.exchanges[-1].caller == goodbye_for(case, turn=2)
    assert goodbye_for(case, turn=2)  # never empty, in the caller's mix


def test_end_on_the_first_spoken_line_is_ignored(make_case: Make, fake_agent: Any) -> None:
    """Small simulators tack [END] onto their opening line; a call can't end before the
    agent has answered once. A bare [END] there still means the caller hung up silently."""
    conv = run_case(
        fake_agent(), ScriptedCaller(["Haan ji, kaun? [END]", "ok bye [END]"]), make_case()
    )
    assert (conv.ended_by, conv.n_turns) == ("caller", 2)
