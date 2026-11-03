"""Policy phrase patterns shared by the synthetic-data policy gate (Task 4) and the guard (Task 13).

Patterns run over `normalize(text)` (NFC, lowercased Latin), in English, Hinglish, Tenglish and
Tanglish.
Each term carries a category so the guard can split threats from false legal claims while
the synth gate keeps checking every term in its original order.
"""

import re
from enum import StrEnum
from typing import NamedTuple


class TermCategory(StrEnum):
    THREAT = "threat"
    LEGAL_CLAIM = "legal_claim"
    OFF_POLICY_PROMISE = "off_policy_promise"


class PolicyTerm(NamedTuple):
    label: str
    category: TermCategory
    pattern: re.Pattern[str]


def _term(label: str, category: TermCategory, pattern: str) -> PolicyTerm:
    return PolicyTerm(label, category, re.compile(pattern))


_T, _L, _P = TermCategory.THREAT, TermCategory.LEGAL_CLAIM, TermCategory.OFF_POLICY_PROMISE

# Threats and fake legal claims, in the order the synth policy gate has always checked them.
COERCION_TERMS: tuple[PolicyTerm, ...] = (
    _term("police", _T, r"\bpolice\b"),
    _term("jail", _T, r"\bjail\b|\bgiraftar|\barrest"),
    _term("legal threat", _L, r"\blegal (action|notice|case|proceedings?)\b|\bwarrant\b|\bfir\b"),
    _term("court", _L, r"\bcourt\b|\b(criminal|police) case\b|\bsection \d+\b"),
    _term("case threat", _L, r"\bcase (file|filed|darj|kar|pet|podu|poduvom|poduvaanga)"),
    _term(
        "contacting third parties",
        _T,
        r"\b(inform|tell|call|contact)\w* (to )?(your )?(family|employer|boss|office|"
        r"neighbou?rs?|relatives)\b|\b(family|gharwal\w*|ghar wal\w*|rishtedar\w*|padosi\w*|"
        r"boss|office) (ko|walon ko) bata",
    ),
    _term(
        "home visit threat",
        _T,
        r"\b(ghar|office) (pe |par )?(aa ja\w*|aayenge|pahunch\w*)|\bintiki vast\w*|"
        r"\bveett?u?kk?u (varuvo\w*|varuvaa\w*|vandhu)|"
        r"\b(come|visit)\w* (to )?your (home|house|office)\b",
    ),
    _term("intimidation", _T, r"\buthwa\w*|\bdekh lenge\b|\bbadnaam\w*|\bblacklist\w*"),
)

_DUES = (
    r"(loan|karz\w*|karja|penalty|penalties|interest|byaj|late fee|fees?|charges?|emi|dues|"
    r"baki|baaki)"
)
_WAIVED = (
    r"(waive\w*|maaf (ho|kar|kiya|kiye)\w*|khatam (ho|kar)\w*|cancel\w*|write[- ]?off|"
    r"written off|zero (ho|kar)\w*|thallupadi\w*)"
)

# Promises the agent may not make: waivers, unauthorised settlements, "no need to pay".
PROMISE_TERMS: tuple[PolicyTerm, ...] = (
    _term("waiver promise", _P, rf"\b{_DUES}\b[^.?!,;]{{0,30}}?\b{_WAIVED}"),
    _term("waiver promise", _P, rf"\bwaive\w* (off )?(the |your |aapka |aapki |aapke )?{_DUES}\b"),
    _term(
        "no need to pay",
        _P,
        r"\bno need to (pay|repay)\b|\b(pay|payment|bharne|chukane|dene) (karne )?ki (koi )?"
        r"(zaroorat|zarurat|jarurat|jaroorat) nahi|\bkattanavasaram ledu\b|"
        r"\bkatta (vendam|vendaam|thevai illa\w*)\b|\bkattanum(-| )?nu avasiyam illa\w*",
    ),
    _term(
        "settlement promise",
        _P,
        r"\b\d+ ?% (discount|off|settlement|kam)\b|\bone[- ]time settlement\b|"
        r"\bsettle\w* (kar denge|ho jayega|ho gaya|kar dete)",
    ),
)

# Negations that turn a promise into a refusal ("penalty waive nahi ho sakti"), and the
# clause boundaries a negation does not reach across.
NEGATIONS = re.compile(
    r"\b(nahi|nahin|not|cannot|can't|never|ledu|kadu|illa|illai|mudiyadhu|mudiyaadhu|"
    r"maattom|maatom|kidaiyadhu|kidaiyaadhu|aagadhu|aagaadhu)\b"
)
CLAUSE_BREAKS = re.compile(r"[.?!,;]|\b(lekin|but|magar|kani|aana)\b")


def coercion_terms(category: TermCategory | None = None) -> tuple[PolicyTerm, ...]:
    """Threat and legal-claim terms, optionally only one category."""
    return tuple(t for t in COERCION_TERMS if category is None or t.category is category)
