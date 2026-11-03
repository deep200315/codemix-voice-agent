"""Deepgram Nova-3 as the ASR stage (`asr: {kind: deepgram}`): one REST request per turn.

The turn's audio goes up as an in-memory 16-bit WAV (nothing is written to disk) to
`POST /v1/listen`. Nova-3 covers Hindi, Telugu and Tamil monolingually and code-switched speech
with `language=multi`, and keyterm prompting boosts the lender's vocabulary.

The transcript's confidence is Deepgram's for the top alternative. It feeds the clarify route
(`routing.asr_confidence_tau`) like Whisper's, but it is a different quantity (Whisper's is the
exp of the mean token log-probability) and runs higher on the same audio, so the threshold
wants recalibrating on Deepgram transcripts before it means the same thing.
"""

import json
from typing import Any

import numpy as np
from pydantic import SecretStr

from codemix.audio.wav import encode_wav
from codemix.components.asr.common import lang_tags_for
from codemix.components.deepgram.client import (
    DeepgramClient,
    DeepgramError,
    Params,
    Transport,
    resolve_api_key,
)
from codemix.config.stages import DeepgramASRConfig
from codemix.domain.enums import Lang
from codemix.domain.transcript import Transcript

LISTEN_PATH = "/v1/listen"


def _flag(value: bool) -> str:
    return "true" if value else "false"


def listen_params(cfg: DeepgramASRConfig) -> list[tuple[str, str]]:
    """The `/v1/listen` query for `cfg`: repeated `keyterm` / `language_hint`, no secrets."""
    params = [
        ("model", cfg.model),
        ("language", cfg.language),
        ("punctuate", _flag(cfg.punctuate)),
        ("smart_format", _flag(cfg.smart_format)),
    ]
    if cfg.mip_opt_out:
        params.append(("mip_opt_out", "true"))
    params += [("language_hint", hint) for hint in cfg.language_hints]
    params += [("keyterm", term) for term in cfg.keyterms]
    return params


def _base_code(code: str) -> str:
    return code.split("-")[0].lower()


def lang_tags(detected: list[str], language: str) -> tuple[Lang, ...]:
    """Call languages from `multi`'s detected languages (most words first), else the request's.

    Only Hindi, Telugu and Tamil map to a call language; English alone says nothing about which.
    """
    codes = detected if detected else [language]
    tags: list[Lang] = []
    for code in codes:
        for tag in lang_tags_for(_base_code(code)):
            if tag not in tags:
                tags.append(tag)
    return tuple(tags)


def transcript_from_response(
    payload: dict[str, Any], *, audio_ms: int, language: str
) -> Transcript:
    """The top alternative of the first channel; an empty transcript if there is none."""
    try:
        alt = payload["results"]["channels"][0]["alternatives"][0]
    except (KeyError, IndexError, TypeError):
        return Transcript(text="", confidence=0.0, audio_ms=audio_ms)
    text = str(alt.get("transcript") or "").strip()
    confidence = float(alt.get("confidence") or 0.0) if text else 0.0
    detected = [str(c) for c in alt.get("languages") or []]
    return Transcript(
        text=text,
        confidence=min(1.0, max(0.0, confidence)),
        audio_ms=audio_ms,
        lang_tags=lang_tags(detected, language),
    )


class DeepgramASR:
    def __init__(
        self,
        cfg: DeepgramASRConfig,
        *,
        api_key: SecretStr | None = None,
        transport: Transport | None = None,
        client: DeepgramClient | None = None,
    ) -> None:
        self.cfg = cfg
        self._client = client or DeepgramClient(
            resolve_api_key(api_key),
            base_url=cfg.base_url,
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
            transport=transport,
        )
        self._params: Params = listen_params(cfg)

    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        audio_ms = round(1000 * audio.size / sr)
        if audio.size == 0:  # nothing to send; Deepgram rejects an empty body
            return Transcript(text="", confidence=0.0, audio_ms=0)
        resp = self._client.post(LISTEN_PATH, self._params, encode_wav(audio, sr), "audio/wav")
        try:
            payload = json.loads(resp.body)
        except ValueError as e:
            raise DeepgramError(f"Deepgram {LISTEN_PATH} returned non-JSON: {e}") from None
        return transcript_from_response(payload, audio_ms=audio_ms, language=self.cfg.language)
