from collections.abc import Callable
from typing import Any

from codemix.domain.dialogue import SessionState
from codemix.domain.enums import Lang, StageName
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
