from codemix.domain.dialogue import SessionState, Turn
from codemix.domain.enums import Speaker
from codemix.domain.retrieval import Chunk
from codemix.domain.transcript import Transcript
from codemix.services.dialogue.signals import detect_signals
from codemix.services.routing.features import extract_features


def _state(*caller: str, streak: int = 0) -> SessionState:
    turns: list[Turn] = []
    for text in caller:
        turns += [Turn(speaker=Speaker.USER, text=text), Turn(speaker=Speaker.AGENT, text="Ji.")]
    return SessionState(
        session_id="s", scenario="collections", turns=tuple(turns[:-1]), angry_streak=streak
    )


def test_features_from_transcript_signals_state_and_retrieval() -> None:
    text = "maine loan nahi liya, galat amount hai"
    transcript = Transcript(text=text, confidence=0.72, audio_ms=1800)
    chunks = [Chunk(id="a", text="x", score=0.41), Chunk(id="b", text="y", score=0.63)]
    state = _state("hello", text, streak=1)

    f = extract_features(transcript, detect_signals(text), state, chunks)

    assert f.intent == "dispute" and f.dispute_flag
    assert f.asr_confidence == 0.72
    assert f.retrieval_top_score == 0.63
    assert f.caller_sentiment < 0
    assert f.turn_index == 1  # second caller turn of the call
    assert f.utterance_length == 7
    assert f.angry_streak == 1
    assert f.small_model_logprob is None


def test_dispute_flag_is_sticky_and_scores_may_be_missing() -> None:
    state = _state("maine loan nahi liya", "theek hai")
    f = extract_features(
        Transcript(text="theek hai", confidence=1.0, audio_ms=0),
        detect_signals("theek hai"),
        state,
        [Chunk(id="a", text="x")],
    )
    assert f.dispute_flag and f.intent == "other"
    assert f.retrieval_top_score is None


def test_first_turn_without_history_is_index_zero() -> None:
    state = SessionState(session_id="s", scenario="collections")
    f = extract_features(Transcript(text="", confidence=0.0, audio_ms=0), detect_signals(""), state)
    assert f.turn_index == 0 and f.utterance_length == 0
