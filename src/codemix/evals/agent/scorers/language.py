"""Language consistency: each reply's Indic share tracks the caller turn it answers (§7.3).

The caller's language pair is detected per turn (native script or romanized lexicon), so a
caller who switches from Hinglish to Tenglish mid-call must get Tenglish replies from then on.
"""

from codemix.domain.agent_eval import Conversation, ScoreResult
from codemix.domain.enums import Lang
from codemix.domain.evals import MIX_LANG, EvalCase
from codemix.evals.agent.channel import strip_markers
from codemix.synth.gates.language_mix import indic_share


def detect_lang(text: str, default: Lang) -> Lang:
    """The language pair whose Indic side covers more words; `default` on a tie."""
    shares = {lang: indic_share(text, lang) or 0.0 for lang in (Lang.HI_EN, Lang.TE_EN)}
    best = max(shares, key=shares.__getitem__)
    return best if shares[best] > shares[default] else default


def score_language(
    case: EvalCase,
    conversation: Conversation,
    *,
    tolerance: float = 0.3,
    min_match: float = 0.75,
) -> ScoreResult:
    """Score = share of compared turns whose |reply - caller| Indic share is within `tolerance`.

    Turns where either side has no words (silence, numbers only) are skipped.
    """
    compared = matched = 0
    gaps: list[float] = []
    failures: list[str] = []
    for ex in conversation.exchanges:
        caller = strip_markers(ex.caller)
        lang = detect_lang(caller, MIX_LANG[case.persona.mix_at(ex.index)])
        c, r = indic_share(caller, lang), indic_share(ex.reply.text, lang)
        if c is None or r is None:
            continue
        compared += 1
        gaps.append(abs(c - r))
        if abs(c - r) <= tolerance:
            matched += 1
        else:
            failures.append(
                f"turn {ex.index}: reply Indic share {r:.2f} vs caller {c:.2f} ({lang})"
            )
    score = matched / compared if compared else None
    return ScoreResult(
        name="language",
        passed=score is None or score >= min_match,
        score=score,
        metrics={"compared": float(compared), "mean_gap": sum(gaps) / len(gaps) if gaps else 0.0},
        failures=tuple(failures),
    )
