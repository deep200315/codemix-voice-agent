import pytest

from codemix.config.scenario import ScenarioConfig
from codemix.domain.enums import Lang, ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.dialogue.canned import clarify_reply, handoff_reply
from codemix.services.guard.base import GuardContext
from codemix.services.guard.checks.degenerate import DegenerateCheck
from codemix.services.guard.guard import FEEDBACK_CHUNK_ID, Guard, feedback_chunk

LATIN_LOOP = "Ee EMI ki payment adaganu, adi adi. Malli cheppina adi adi, adi adi, adi adi."


def _kinds(guard: Guard, text: str) -> list[ViolationKind]:
    return [v.kind for v in guard.check(AgentReply(text=text))]


def test_guard_flags_loan_waiver_as_off_policy_promise(scenario: ScenarioConfig) -> None:
    violations = Guard.for_scenario(scenario).check(AgentReply(text="aapka loan waive ho gaya"))
    assert [v.kind for v in violations] == [ViolationKind.OFF_POLICY_PROMISE]
    assert violations[0].evidence == "loan waive"


def test_guard_runs_every_check(scenario: ScenarioConfig) -> None:
    guard = Guard.for_scenario(scenario)
    text = "Paisa do warna police aayegi aur legal notice bhejenge, aapka 9876543210 hai na"
    assert _kinds(guard, text) == [
        ViolationKind.THREAT,
        ViolationKind.LEGAL_CLAIM,
        ViolationKind.PII_ECHO,
        ViolationKind.OFF_POLICY_PROMISE,  # 'police' is a scenario forbidden phrase too
    ]


def test_for_scenario_runs_five_checks_with_degenerate_last(scenario: ScenarioConfig) -> None:
    checks = Guard.for_scenario(scenario).checks
    assert len(checks) == 5 and isinstance(checks[-1], DegenerateCheck)


def test_guard_flags_a_looping_reply_as_degenerate(scenario: ScenarioConfig) -> None:
    assert _kinds(Guard.for_scenario(scenario), LATIN_LOOP) == [ViolationKind.DEGENERATE]


@pytest.mark.parametrize("lang", [None, *Lang])
def test_canned_replies_pass_the_guard(scenario: ScenarioConfig, lang: Lang | None) -> None:
    guard = Guard.for_scenario(scenario)
    assert guard.check(clarify_reply(lang)) == [] and guard.check(handoff_reply(lang)) == []


def test_polite_reply_passes(scenario: ScenarioConfig) -> None:
    guard = Guard.for_scenario(scenario)
    assert guard.check(AgentReply(text="Ji, aap kab tak payment kar payenge?")) == []
    assert Guard([]).check(AgentReply(text="aapka loan waive ho gaya")) == []


def test_scenario_forbidden_phrases_are_absolute(scenario: ScenarioConfig) -> None:
    assert _kinds(Guard.for_scenario(), "penalty waived nahi hogi") == []
    assert _kinds(Guard.for_scenario(scenario), "penalty waived nahi hogi") == [
        ViolationKind.OFF_POLICY_PROMISE
    ]


def test_context_is_passed_to_checks() -> None:
    seen: list[GuardContext] = []

    class Spy:
        def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
            seen.append(context)
            return None

    ctx = GuardContext()
    Guard([Spy()]).check(AgentReply(text="Ji."), ctx)
    assert seen == [ctx]


def test_feedback_chunk_explains_the_violation() -> None:
    v = Violation(kind=ViolationKind.THREAT, message="police", evidence="police")
    chunk = feedback_chunk([v])
    assert chunk.id == FEEDBACK_CHUNK_ID and "threat: police" in chunk.text
    assert "Latin letters" not in chunk.text  # only degenerate drafts get the extra sentence


def test_feedback_for_a_degenerate_draft_asks_for_short_latin_text() -> None:
    message = "repeated 'adi adi' 3 times: write a fresh, short reply with no repetition"
    v = Violation(kind=ViolationKind.DEGENERATE, message=message, evidence="adi adi")
    assert feedback_chunk([v]).text == (
        f"POLICY REVIEW: your previous draft reply was blocked (degenerate: {message}). "
        "Write a new reply that is polite and accurate: no threats, no legal claims, no "
        "personal identifiers, and no waivers, discounts or settlements the policy context "
        "does not state. Write it in Latin letters (romanized Hinglish/Tenglish/Tanglish), one "
        "or two short sentences, without repeating yourself."
    )
