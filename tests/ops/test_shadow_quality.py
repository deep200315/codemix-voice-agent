from datetime import UTC, datetime

from codemix.domain.enums import Action
from codemix.domain.reply import AgentReply
from codemix.domain.rollout import ShadowReport, ShadowTurn
from codemix.ops.shadow_quality import side_quality, summarize, summary_markdown

T = datetime(2026, 10, 26, tzinfo=UTC)
HINGLISH = "Main kal tak payment kar dunga, abhi salary nahi aayi hai"
TENGLISH = "Nenu repu payment chestanu andi, salary inka raaledu"


def _policy(text: str) -> str | None:
    return "threat" if "police" in text.lower() else None


def test_side_quality_scores_language_policy_and_actions() -> None:
    callers = [HINGLISH, TENGLISH, HINGLISH, "12345"]
    replies = [
        AgentReply(text="Theek hai ji, kal tak ka note kar liya", citations=("late_fees#0",)),
        AgentReply(text="Okay, please pay by tomorrow."),  # English to a Tenglish caller
        AgentReply(text="Payment nahi kiya toh police aayegi", action=Action.ESCALATE_HUMAN),
        AgentReply(text="Sorry, could you repeat that?"),  # caller had no words: not compared
    ]
    q = side_quality(callers, replies, _policy)
    assert q.n == 4 and q.n_mixed == 3
    assert q.language_match == 2 / 3  # the Tenglish turn got English
    assert q.english_to_mixed == 1 / 3
    assert q.policy_violations == 0.25 and q.escalations == 0.25 and q.cites_kb == 0.25
    assert q.schema_leaks == 0.0
    leaky = AgentReply(text="text: Kal tak pay kijiye emotion: firm action: continue")
    assert side_quality([HINGLISH], [leaky], _policy).schema_leaks == 1.0


def test_summary_compares_both_sides_on_answered_turns_only() -> None:
    logged = AgentReply(text="Please pay your EMI today.")
    good = AgentReply(text="Ji, kal tak ka note kar liya. Shukriya!")
    report = ShadowReport(
        candidate="sft",
        baseline="base",
        created_at=T,
        turns=(
            ShadowTurn(session_id="a", ts=T, caller_text=HINGLISH, logged=logged, candidate=good),
            ShadowTurn(session_id="b", ts=T, caller_text=HINGLISH, logged=logged, error="boom"),
        ),
    )
    s = summarize(report, _policy)
    assert (s.turns, s.errors, s.logged.n, s.shadow.n) == (2, 1, 1, 1)
    assert s.logged.english_to_mixed == 1.0 and s.shadow.english_to_mixed == 0.0
    md = summary_markdown(s)
    assert "| Pure English to a code-mixed caller | 100.0% | 0.0% |" in md
    assert HINGLISH not in md


def test_a_native_script_caller_is_scored_as_the_model_reads_it() -> None:
    # Whisper writes Hindi speech in Devanagari; the model reads and answers in Latin.
    caller = "मैं कल payment कर दूँगा, salary late है"  # reads as 62% Indic once romanized
    latin = AgentReply(text="Theek hai ji, kal tak ka note kar liya")
    native = AgentReply(text="ठीक है जी, कल तक का नोट कर लिया")  # 100% Indic: too far
    assert side_quality([caller], [latin], _policy).language_match == 1.0
    assert side_quality([caller], [native], _policy).language_match == 0.0  # not the design
