from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from codemix.domain.dialogue import Turn
from codemix.domain.evals import JudgeScore


@runtime_checkable
class Judge(Protocol):
    def score(self, rubric: str, conversation: Sequence[Turn]) -> JudgeScore: ...
