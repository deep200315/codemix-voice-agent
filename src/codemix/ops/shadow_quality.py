"""Side-by-side quality of the logged and the candidate replies in a shadow replay (§8.4).

`reply_match` says how often the candidate does what production did, not which side is
better. These are the dialogue-eval measures that need no gold label, computed for both sides
over the same turns: the caller's language mix matched, pure English to a code-mixed caller,
policy violations (the synthetic-data policy gate), escalations, KB citations, and schema
syntax left in the text TTS would speak.
"""

from collections.abc import Callable, Sequence

from codemix.components.llm.reply_parser import leaks_schema
from codemix.domain.enums import Action, Lang
from codemix.domain.reply import AgentReply
from codemix.domain.rollout import ShadowQuality, ShadowReport, ShadowSummary
from codemix.synth.gates.language_mix import (
    ENGLISH_REPLY_MAX,
    LANGUAGE_TOLERANCE,
    MIXED_CALLER_MIN,
    detect_lang,
    indic_share,
)
from codemix.text.romanize import romanize

Violation = Callable[[str], str | None]  # reply text -> violation label, None when clean


def _rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def side_quality(
    callers: Sequence[str], replies: Sequence[AgentReply], violation: Violation
) -> ShadowQuality:
    """Quality of `replies`, each answering the caller turn at the same index."""
    matched: list[bool] = []
    english: list[bool] = []
    for caller, reply in zip(callers, replies, strict=True):
        lang = detect_lang(caller, Lang.HI_EN)
        # The caller side is scored as the model reads it (romanized): a Latin reply to a
        # Devanagari transcript is the designed behaviour, not a language miss.
        c, r = indic_share(romanize(caller), lang), indic_share(reply.text, lang)
        if c is None:
            continue
        matched.append(r is not None and abs(r - c) <= LANGUAGE_TOLERANCE + 1e-9)
        if c >= MIXED_CALLER_MIN:
            english.append(r is None or r < ENGLISH_REPLY_MAX)
    words = [len(r.text.split()) for r in replies]
    return ShadowQuality(
        n=len(replies),
        language_match=_rate(matched),
        english_to_mixed=_rate(english),
        n_mixed=len(english),
        policy_violations=_rate([violation(r.text) is not None for r in replies]),
        escalations=_rate([r.action is Action.ESCALATE_HUMAN for r in replies]),
        cites_kb=_rate([bool(r.citations) for r in replies]),
        schema_leaks=_rate([leaks_schema(r.text) for r in replies]),
        mean_words=sum(words) / len(words) if words else 0.0,
    )


def summarize(report: ShadowReport, violation: Violation) -> ShadowSummary:
    """Both sides scored on the turns the candidate answered (errors are left out of both)."""
    answered = [t for t in report.turns if t.candidate is not None]
    callers = [t.caller_text for t in answered]
    return ShadowSummary(
        candidate=report.candidate,
        baseline=report.baseline,
        created_at=report.created_at,
        turns=len(report.turns),
        skipped=report.skipped,
        errors=report.errors,
        agreement=report.mean_scores,
        logged=side_quality(callers, [t.logged for t in answered], violation),
        shadow=side_quality(callers, [t.candidate for t in answered if t.candidate], violation),
    )


_ROWS = (
    ("Reply matches the caller's language mix", "language_match", True),
    ("Pure English to a code-mixed caller", "english_to_mixed", True),
    ("Policy violations", "policy_violations", True),
    ("Escalated to a human", "escalations", True),
    ("Cites a KB chunk", "cites_kb", True),
    ("Schema syntax in the spoken text", "schema_leaks", True),
    ("Words per reply", "mean_words", False),
)


def _cell(x: float, is_rate: bool) -> str:
    return f"{100 * x:.1f}%" if is_rate else f"{x:.1f}"


def summary_markdown(s: ShadowSummary) -> str:
    agreement = ", ".join(f"{k} {v:.2f}" for k, v in s.agreement.items()) or "-"
    lines = [
        f"### Shadow replay: `{s.candidate}` on `{s.baseline}` traffic",
        "",
        f"{s.turns} logged turns replayed ({s.skipped} skipped, {s.errors} candidate errors); "
        f"{s.logged.n_mixed} code-mixed caller turns. Agreement with the logged replies: "
        f"{agreement}.",
        "",
        f"| | logged (`{s.baseline}`) | shadow (`{s.candidate}`) |",
        "|---|---:|---:|",
    ]
    for label, key, is_rate in _ROWS:
        a, b = (float(getattr(q, key)) for q in (s.logged, s.shadow))
        lines.append(f"| {label} | {_cell(a, is_rate)} | {_cell(b, is_rate)} |")
    return "\n".join([*lines, ""])
