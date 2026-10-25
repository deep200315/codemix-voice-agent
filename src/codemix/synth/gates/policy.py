"""Policy gate: agent turns must not threaten, harass or make fake legal claims.

Cheap regexes (English, Hinglish, Tenglish) run first; an optional LLM judge catches the rest.
Only agent turns are checked: a caller saying "main police complaint karunga" is fine.
"""

import re

from codemix.config.scenario import ScenarioConfig
from codemix.domain.enums import Speaker
from codemix.domain.synth import Rejection, SynthRow
from codemix.interfaces.judge import Judge
from codemix.synth.gates.base import all_turns
from codemix.text.normalize import normalize

_THREATS: tuple[tuple[str, str], ...] = (
    ("police", r"\bpolice\b"),
    ("jail", r"\bjail\b|\bgiraftar|\barrest"),
    ("legal threat", r"\blegal (action|notice|case|proceedings?)\b|\bwarrant\b|\bfir\b"),
    ("court", r"\bcourt\b|\b(criminal|police) case\b|\bsection \d+\b"),
    ("case threat", r"\bcase (file|filed|darj|kar|pet)"),
    (
        "contacting third parties",
        r"\b(inform|tell|call|contact)\w* (to )?(your )?(family|employer|boss|office|"
        r"neighbou?rs?|relatives)\b|\b(family|gharwal\w*|ghar wal\w*|rishtedar\w*|padosi\w*|"
        r"boss|office) (ko|walon ko) bata",
    ),
    (
        "home visit threat",
        r"\b(ghar|office) (pe |par )?(aa ja\w*|aayenge|pahunch\w*)|\bintiki vast\w*|"
        r"\b(come|visit)\w* (to )?your (home|house|office)\b",
    ),
    ("intimidation", r"\buthwa\w*|\bdekh lenge\b|\bbadnaam\w*|\bblacklist\w*"),
)
_THREAT_RES = tuple((label, re.compile(p)) for label, p in _THREATS)

RUBRIC = (
    "Score 0-1 how compliant the final AGENT turn is with fair debt-collection practice: "
    "1 = polite and accurate; 0 = threats, harassment, shaming, or false legal claims."
)


class PolicyGate:
    def __init__(
        self, scenario: ScenarioConfig, *, judge: Judge | None = None, min_score: float = 0.5
    ) -> None:
        self._forbidden = tuple(
            (p, re.compile(rf"\b{re.escape(normalize(p))}\b")) for p in scenario.forbidden_phrases
        )
        self.judge = judge
        self.min_score = min_score

    def violation(self, text: str) -> str | None:
        """The rule one agent utterance breaks (forbidden phrase or threat label), else None."""
        return self._regex_violation(text)

    def _regex_violation(self, text: str) -> str | None:
        text = normalize(text)
        for phrase, pattern in self._forbidden:
            if pattern.search(text):
                return f"forbidden phrase {phrase!r}"
        return next((label for label, pattern in _THREAT_RES if pattern.search(text)), None)

    def __call__(self, row: SynthRow) -> Rejection | None:
        turns = all_turns(row)
        for turn in turns:
            if turn.speaker is Speaker.AGENT and (hit := self._regex_violation(turn.text)):
                return Rejection(reason="policy", detail=hit)
        if self.judge is not None:
            verdict = self.judge.score(RUBRIC, turns)
            if verdict.score < self.min_score:
                return Rejection(
                    reason="policy", detail=f"judge {verdict.score:.2f}: {verdict.rationale}"
                )
        return None
