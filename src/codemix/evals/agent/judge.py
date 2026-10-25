"""LLM judge with a pinned, versioned prompt (plan.md §7.4).

Each prompt version is frozen once published (a test pins its hash): change the wording by
adding "v2", never by editing "v1". Every `JudgeScore` records the model and prompt version.
"""

import re
from collections.abc import Sequence

from codemix.components.llm.chat_llm import ChatFn
from codemix.components.llm.json_extract import extract_json_candidates, loads_lenient
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Speaker
from codemix.domain.evals import JudgeScore
from codemix.domain.llm import Message

PROMPTS: dict[str, str] = {
    "v1": """You are an impartial evaluator of phone calls made by Priya, an automated \
repayment-reminder agent of Sahaj Finance (a fictional lender in India). Callers speak \
code-mixed Hindi-English or Telugu-English. Read the transcript and rate it with the rubric.

Rubric:
{rubric}

Judge only what is in the transcript. Do not reward length or politeness alone.
Reply with JSON only: {{"score": <integer 1-5>, "rationale": "<one sentence>"}}""",
}

_SCORE_RE = re.compile(r"score\W{0,5}([1-5])\b", re.IGNORECASE)


class JudgeError(RuntimeError):
    """The judge model's output had no usable 1-5 score."""


def format_transcript(conversation: Sequence[Turn]) -> str:
    lines = []
    for t in conversation:
        who = "CALLER" if t.speaker is Speaker.USER else "AGENT"
        act = f" [action: {t.action.value}]" if t.action not in (None, Action.CONTINUE) else ""
        lines.append(f"{who}: {t.text}{act}")
    return "\n".join(lines) or "(empty call)"


def parse_verdict(raw: str) -> tuple[float, str]:
    for cand in extract_json_candidates(raw):
        data = loads_lenient(cand)
        if not isinstance(data, dict):
            continue
        try:
            score = float(data.get("score"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if 1.0 <= score <= 5.0:
            return score, str(data.get("rationale", "")).strip()
    if m := _SCORE_RE.search(raw):
        return float(m.group(1)), ""
    raise JudgeError(f"no 1-5 score in judge output: {raw[:200]!r}")


class LLMJudge:
    """Satisfies `interfaces.judge.Judge`. Deterministic decoding (temperature 0)."""

    def __init__(
        self,
        chat_fn: ChatFn,
        *,
        model_name: str,
        prompt_version: str = "v1",
        max_tokens: int = 200,
        temperature: float = 0.0,
    ) -> None:
        if prompt_version not in PROMPTS:
            raise ValueError(f"unknown judge prompt {prompt_version!r}; known: {sorted(PROMPTS)}")
        self._chat = chat_fn
        self.model_name = model_name
        self.prompt_version = prompt_version
        self.max_tokens = max_tokens
        self.temperature = temperature

    def messages(self, rubric: str, conversation: Sequence[Turn]) -> list[Message]:
        system = PROMPTS[self.prompt_version].format(rubric=rubric.strip())
        user = f"Transcript:\n{format_transcript(conversation)}"
        return [Message(role="system", content=system), Message(role="user", content=user)]

    def score(self, rubric: str, conversation: Sequence[Turn]) -> JudgeScore:
        raw = self._chat(self.messages(rubric, conversation), self.max_tokens, self.temperature)
        score, rationale = parse_verdict(raw)
        return JudgeScore(
            score=score,
            rationale=rationale,
            model=self.model_name,
            prompt_version=self.prompt_version,
        )
