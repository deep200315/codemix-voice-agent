from collections.abc import Callable
from typing import Any

from codemix.components.llm.reply_parser import ParseResult
from codemix.domain.dialogue import SessionState, Turn
from codemix.domain.enums import Lang, Speaker, StageName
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
    assert rag.attributes == {
        "n_chunks": 1,
        "chunk_ids": "policy-1",
        "scores": "-",
        "query_form": "as_heard",  # a retriever without forms searches the query as given
        "native_script": False,
    }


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


def test_retrieval_gets_the_turn_as_heard_and_the_span_its_form(
    make_llm: Callable[..., Any], retriever: Any
) -> None:
    heard = "मैंने पहले ही भर दिया है"
    romanized = "mainne pahle hi bhar diya hai"
    state = SessionState(session_id="s", scenario="collections", lang=Lang.HI_EN)
    state = state.with_turn(Turn(speaker=Speaker.USER, text=romanized))
    turn = TurnInput(
        state, Transcript(text=romanized, confidence=0.9, audio_ms=1000), detect_signals(heard)
    )
    retriever.query_form = "fused"
    llm = make_llm()
    rec = Tracer().trace()
    RagLLMResponder(llm, retriever, k=2).respond(
        TurnInput(turn.state, turn.transcript, turn.signals, heard=heard), rec.stage
    )
    assert retriever.queries == [heard]
    assert llm.calls[0][0][-1].text == romanized  # the model still reads Latin
    rag = rec.build().span(StageName.RAG)
    assert rag is not None
    assert (rag.attributes["query_form"], rag.attributes["native_script"]) == ("fused", True)
