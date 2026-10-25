import numpy as np
import pytest

from codemix.apps.server.errors import ErrorCode, ProtocolError
from codemix.apps.server.session import Session
from codemix.audio.io import float_to_pcm16


def _code(session: Session) -> ErrorCode:
    with pytest.raises(ProtocolError) as e:
        session.take_utterance()
    return e.value.code


def test_buffers_frames_into_one_utterance_and_resets() -> None:
    session = Session(config="stub")
    session.add_audio(float_to_pcm16(np.full(800, 0.5)))
    session.add_audio(float_to_pcm16(np.full(800, -0.5)))
    assert session.buffered_ms == 100.0

    audio = session.take_utterance()
    assert audio.dtype == np.float32 and audio.size == 1_600
    assert audio[0] == pytest.approx(0.5, abs=1e-4) and audio[-1] == pytest.approx(-0.5, abs=1e-4)
    assert session.utterances == 1 and session.buffered_ms == 0.0
    assert _code(session) is ErrorCode.NO_AUDIO


def test_length_guard_drops_the_utterance_until_it_ends() -> None:
    session = Session(config="stub", max_utterance_s=0.1)  # 1,600 samples
    session.add_audio(b"\x00" * 3_200)  # exactly at the limit is fine
    assert session.take_utterance().size == 1_600

    session.add_audio(b"\x00" * 3_000)
    session.add_audio(b"\x00" * 400)  # crosses the limit
    session.add_audio(b"\x00" * 2)  # still dropped
    assert session.buffered_ms == 0.0
    assert _code(session) is ErrorCode.UTTERANCE_TOO_LONG
    session.add_audio(b"\x00" * 2)
    assert session.take_utterance().size == 1


def test_odd_byte_count_is_bad_audio() -> None:
    session = Session(config="stub")
    session.add_audio(b"\x00\x01\x02")
    assert _code(session) is ErrorCode.BAD_AUDIO


def test_restart_starts_or_resumes_a_call() -> None:
    session = Session(config="stub")
    first_id = session.session_id
    session.add_audio(b"\x00\x00")
    session.restart()
    assert session.session_id != first_id and session.buffered_ms == 0.0
    session.restart(session_id="call-1", config="baseline")
    assert (session.session_id, session.config) == ("call-1", "baseline")
    session.restart(session_id="call-1")
    assert session.config == "baseline"
