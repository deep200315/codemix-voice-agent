from collections.abc import Sequence

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.evals import JudgeScore
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.routing import TurnFeatures
from codemix.training.router_labels import RUBRIC, label_turn


class Fixed:
    def __init__(self, text: str) -> None:
        self.text = text
        self.seen: list[tuple[list[Turn], list[Chunk]]] = []

    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        self.seen.append((list(history), list(context)))
        return AgentReply(text=self.text)


class LengthJudge:
    """Longer replies score higher; records what it was shown."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Turn]]] = []

    def score(self, rubric: str, conversation: Sequence[Turn]) -> JudgeScore:
        self.calls.append((rubric, list(conversation)))
        return JudgeScore(score=float(len(conversation[-1].text.split())))


def test_label_turn_judges_both_replies_on_the_same_turn() -> None:
    history = [Turn(speaker=Speaker.USER, text="maine loan nahi liya")]
    chunks = [Chunk(id="dispute-1", text="Disputes are verified within 7 days.")]
    features = TurnFeatures(
        intent="dispute", asr_confidence=0.9, turn_index=0, dispute_flag=True, utterance_length=4
    )
    small, large, judge = Fixed("Ji."), Fixed("Ji, hum 7 din mein verify karenge."), LengthJudge()

    row = label_turn(
        features, history, chunks, small=small, large=large, judge=judge, id="t1", call_id="c1"
    )

    assert (row.small_score, row.large_score) == (1.0, 7.0)
    assert row.prefers_large(delta=1.0) and row.features == features
    assert small.seen == large.seen == [(history, chunks)]
    rubric, conversation = judge.calls[1]
    assert rubric == RUBRIC and conversation[-1].speaker is Speaker.AGENT
    assert conversation[:-1] == history
