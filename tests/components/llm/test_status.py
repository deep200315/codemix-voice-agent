from collections.abc import Sequence

from codemix.components.llm.reply_parser import ParseResult
from codemix.components.llm.status import StatusLLM, reply_with_status
from codemix.domain.dialogue import Turn
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk


class Plain:
    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        return AgentReply(text="Ji.")


class Reporting(Plain):
    def reply_with_status(self, history: Sequence[Turn], context: Sequence[Chunk]) -> ParseResult:
        return ParseResult(reply=AgentReply(text="prose"), ok=False, error="no JSON object found")


def test_status_comes_from_llms_that_report_it() -> None:
    assert isinstance(Reporting(), StatusLLM)
    result = reply_with_status(Reporting(), [], [])
    assert not result.ok and result.error == "no JSON object found"


def test_plain_llms_are_trusted() -> None:
    assert not isinstance(Plain(), StatusLLM)
    result = reply_with_status(Plain(), [], [])
    assert result.ok and result.reply.text == "Ji."
