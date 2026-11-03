from collections.abc import Callable
from typing import Any

from codemix.components.llm.reply_parser import ParseResult
from codemix.domain.dialogue import SessionState
from codemix.domain.enums import Lang, StageName
from codemix.domain.reply import AgentReply
from codemix.domain.transcript import Transcript
from codemix.services.dialogue.responder import RagLLMResponder, TurnInput
from codemix.services.dialogue.signals import detect_signals
from codemix.services.pipeline.tracer import Tracer


def test_rag_span_records_retrieved_chunk_ids(make_llm: Callable[..., Any], retriever: Any) -> None:
    text = "salary late aayi hai"
    turn = TurnInput(
        SessionState(session_id="s", scenario="collections", lang=Lang.HI_EN),
        Transcript(text=text, confidence=0.9, audio_ms=1000),
        detect_signals(text),
    )
    rec = Tracer().trace()
    RagLLMResponder(make_llm(), retriever, k=2).respond(turn, rec.stage)
    rag = rec.build().span(StageName.RAG)
    assert rag is not None
    assert rag.attributes == {"n_chunks": 1, "chunk_ids": "policy-1", "scores": "-"}


def test_llm_span_records_the_finish_reason_when_the_backend_reports_it(
    make_llm: Callable[..., Any], retriever: Any
) -> None:
    class CutOff:
        def reply(self, history: Any, context: Any) -> AgentReply:
            return self.reply_with_status(history, context).reply

        def reply_with_status(self, history: Any, context: Any) -> ParseResult:
            return ParseResult(reply=AgentReply(text="Ji, aap"), ok=False, finish_reason="length")

    text = "salary late aayi hai"
    turn = TurnInput(
        SessionState(session_id="s", scenario="collections", lang=Lang.HI_EN),
        Transcript(text=text, confidence=0.9, audio_ms=1000),
        detect_signals(text),
    )
    spans = []
    for llm in (CutOff(), make_llm()):
        rec = Tracer().trace()
        RagLLMResponder(llm, retriever, k=2).respond(turn, rec.stage)
        spans.append(rec.build().span(StageName.LLM))
    cut, plain = spans
    assert cut is not None and cut.attributes["finish_reason"] == "length"
    assert plain is not None and "finish_reason" not in plain.attributes  # cannot tell
