"""Policy gate: agent turns must not threaten, harass or make fake legal claims.

Cheap regexes (English, Hinglish, Tenglish; shared with the guard via `text/policy_terms.py`)
run first; an optional LLM judge catches the rest.
Only agent turns are checked: a caller saying "main police complaint karunga" is fine.
The scenario's `guard.allow_terms` drop terms by label, as in the guard.
"""

import re

from codemix.config.scenario import ScenarioConfig
from codemix.domain.enums import Speaker
from codemix.domain.synth import Rejection, SynthRow
from codemix.interfaces.judge import Judge
from codemix.synth.gates.base import all_turns
from codemix.text.normalize import normalize
from codemix.text.policy_terms import COERCION_TERMS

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
        allow = set(scenario.guard.allow_terms)
        self._terms = tuple(t for t in COERCION_TERMS if t.label not in allow)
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
        return next((t.label for t in self._terms if t.pattern.search(text)), None)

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
