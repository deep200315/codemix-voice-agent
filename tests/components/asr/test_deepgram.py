import json
import urllib.parse
from typing import Any

import numpy as np
import pytest
from pydantic import SecretStr

from codemix.audio.wav import decode_wav
from codemix.components.asr.deepgram import DeepgramASR, lang_tags, transcript_from_response
from codemix.components.deepgram.client import DeepgramError, HttpResponse
from codemix.components.factory import build_asr
from codemix.config.stages import DeepgramASRConfig
from codemix.domain.enums import Lang
from codemix.interfaces.asr import ASR

KEY = SecretStr("dg-asr-key")


def _listen(transcript: str, confidence: float, languages: list[str] | None = None) -> bytes:
    alt: dict[str, Any] = {"transcript": transcript, "confidence": confidence, "words": []}
    if languages is not None:
        alt["languages"] = languages
    payload = {"metadata": {"duration": 1.0}, "results": {"channels": [{"alternatives": [alt]}]}}
    return json.dumps(payload, ensure_ascii=False).encode()


def _asr(fake: Any, **cfg: Any) -> DeepgramASR:
    return DeepgramASR(DeepgramASRConfig(**cfg), api_key=KEY, transport=fake)


def test_request_carries_the_config_and_the_audio_as_wav(fake_deepgram: Any) -> None:
    fake = fake_deepgram(HttpResponse(200, _listen("EMI kal bharunga", 0.93, ["hi", "en"])))
    asr = _asr(
        fake,
        language="multi",
        language_hints=["hi", "en"],
        keyterms=["EMI", "auto-debit", "due date"],
        base_url="https://api.in.deepgram.com",
    )
    audio = (0.1 * np.sin(np.arange(8_000) / 5)).astype(np.float32)
    asr.transcribe(audio, 16_000)
    [req] = fake.requests
    url = urllib.parse.urlsplit(req.url)
    assert (url.scheme, url.netloc, url.path) == ("https", "api.in.deepgram.com", "/v1/listen")
    assert urllib.parse.parse_qsl(url.query) == [
        ("model", "nova-3"),
        ("language", "multi"),
        ("punctuate", "false"),
        ("smart_format", "false"),
        ("mip_opt_out", "true"),
        ("language_hint", "hi"),
        ("language_hint", "en"),
        ("keyterm", "EMI"),
        ("keyterm", "auto-debit"),
        ("keyterm", "due date"),
    ]
    assert "keyterm=due%20date" in url.query
    assert req.headers["Content-Type"] == "audio/wav"
    assert req.headers["Authorization"] == "Token dg-asr-key"
    assert "dg-asr-key" not in req.url
    sent, sr = decode_wav(req.body)
    assert sr == 16_000 and np.max(np.abs(sent - audio)) < 1e-4


def test_response_becomes_a_transcript(fake_deepgram: Any) -> None:
    fake = fake_deepgram(HttpResponse(200, _listen("मैं कल payment करूँगा", 0.87, ["hi", "en"])))
    t = _asr(fake).transcribe(np.zeros(24_000, dtype=np.float32), 16_000)
    assert t.text == "मैं कल payment करूँगा"
    assert t.confidence == pytest.approx(0.87)
    assert t.audio_ms == 1500
    assert t.lang_tags == (Lang.HI_EN,)


def test_monolingual_language_tags_come_from_the_request() -> None:
    assert lang_tags([], "te") == (Lang.TE_EN,)
    assert lang_tags([], "hi") == (Lang.HI_EN,)
    assert lang_tags([], "en-IN") == ()
    assert lang_tags(["en", "te"], "multi") == (Lang.TE_EN,)
    assert lang_tags(["hi", "te", "hi"], "multi") == (Lang.HI_EN, Lang.TE_EN)


def test_silence_and_odd_payloads_are_empty_transcripts() -> None:
    empty = transcript_from_response({"results": {"channels": []}}, audio_ms=500, language="hi")
    assert (empty.text, empty.confidence, empty.audio_ms) == ("", 0.0, 500)
    blank = transcript_from_response(json.loads(_listen("", 0.99)), audio_ms=500, language="hi")
    assert blank.text == "" and blank.confidence == 0.0
    clamped = transcript_from_response(
        json.loads(_listen("haan", 1.2)), audio_ms=500, language="hi"
    )
    assert clamped.confidence == 1.0


def test_empty_audio_sends_nothing(fake_deepgram: Any) -> None:
    fake = fake_deepgram()
    t = _asr(fake).transcribe(np.zeros(0, dtype=np.float32), 16_000)
    assert t.text == "" and t.audio_ms == 0 and fake.requests == []


def test_api_errors_surface_without_the_key(fake_deepgram: Any) -> None:
    body = b'{"err_code": "INSUFFICIENT_PERMISSIONS", "err_msg": "Project lacks nova-3"}'
    fake = fake_deepgram(HttpResponse(403, body))
    with pytest.raises(DeepgramError, match="INSUFFICIENT_PERMISSIONS: Project lacks") as e:
        _asr(fake).transcribe(np.zeros(1600, dtype=np.float32), 16_000)
    assert "dg-asr-key" not in str(e.value)


def test_non_json_success_is_an_error(fake_deepgram: Any) -> None:
    fake = fake_deepgram(HttpResponse(200, b"<html>"))
    with pytest.raises(DeepgramError, match="non-JSON"):
        _asr(fake).transcribe(np.zeros(1600, dtype=np.float32), 16_000)


def test_factory_builds_it_with_the_key_from_the_environment(deepgram_key: str) -> None:
    asr = build_asr(DeepgramASRConfig(language="te"))
    assert isinstance(asr, DeepgramASR) and isinstance(asr, ASR)
