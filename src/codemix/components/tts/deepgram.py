"""Deepgram Flux TTS as the voice (`tts: {kind: deepgram}`), spoken one sentence at a time.

The reply goes through the same front end as Parler and IndicF5 (`frontend.spoken_form`), so
whatever it learns (numbers as words, which Flux's early-access Telugu and Tamil voices need)
applies here too; `romanize` writes it in Latin instead, for a voice that reads romanized
Hinglish/Tenglish better (which script wins is measured with `codemix eval-tts`). The emotion
sets Flux's `expressivity` dial, conservatively (`DeepgramTTSConfig.expressivity`).

`transport: rest` sends a request per sentence; `transport: websocket` queues every sentence
on one connection, which saves the per-request setup and so lowers time to first audio.
Either way `speak_stream` yields one float32 chunk per sentence at `sample_rate`; audio is
rendered at the nearest rate Flux offers and resampled if that is not `sample_rate` itself.
"""

from collections.abc import Iterator

import numpy as np
from pydantic import SecretStr

from codemix.audio.io import resample
from codemix.components.deepgram.client import DeepgramClient, Transport, resolve_api_key
from codemix.components.deepgram.speak import RestSpeak, SpeakTransport, speak_params
from codemix.components.deepgram.speak_ws import WebSocketSpeak, WsConnect, websockets_connect
from codemix.components.tts.chunking import sentence_chunks
from codemix.components.tts.frontend import spoken_form
from codemix.config.stages import DEEPGRAM_TTS_RATES, DeepgramTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.text.romanize import romanize


def render_rate(sample_rate: int) -> int:
    """The Flux rate to request for `sample_rate`: itself if offered, else the nearest above
    it (downsampling loses nothing), else the highest."""
    if sample_rate in DEEPGRAM_TTS_RATES:
        return sample_rate
    above = [r for r in DEEPGRAM_TTS_RATES if r > sample_rate]
    return min(above) if above else max(DEEPGRAM_TTS_RATES)


class DeepgramTTS:
    def __init__(
        self,
        cfg: DeepgramTTSConfig,
        *,
        api_key: SecretStr | None = None,
        transport: Transport | None = None,
        ws_connect: WsConnect = websockets_connect,
        speaker: SpeakTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self._render_rate = render_rate(cfg.sample_rate)
        if speaker is None:
            client = DeepgramClient(
                resolve_api_key(api_key),
                base_url=cfg.base_url,
                timeout_s=cfg.timeout_s,
                max_retries=cfg.max_retries,
                transport=transport,
            )
            speaker = (
                WebSocketSpeak(client, ws_connect)
                if cfg.transport == "websocket"
                else RestSpeak(client)
            )
        self._speaker = speaker

    def voice(self, lang: Lang) -> str:
        try:
            return self.cfg.voices[lang]
        except KeyError:
            have = ", ".join(self.cfg.voices)
            raise ValueError(f"no Deepgram voice for {lang} (tts.voices has: {have})") from None

    def spoken_text(self, text: str, lang: Lang) -> str:
        """`text` as this voice is sent it: the shared front end, then romanized if asked."""
        cfg = self.cfg
        text = spoken_form(
            text,
            lang,
            transliterate=cfg.transliterate,
            loanwords=cfg.loanwords,
            spell_remaining=cfg.spell_remaining,
        )
        return romanize(text) if cfg.romanize else text

    def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
        """Mono float32 at `self.sample_rate`, one chunk per sentence; nothing for blank text."""
        cfg = self.cfg
        sentences = sentence_chunks(self.spoken_text(text, lang), cfg.max_chars_per_chunk)
        if not sentences:
            return
        params = speak_params(
            self.voice(lang),
            sample_rate=self._render_rate,
            speed=cfg.speed,
            expressivity=cfg.expressivity.get(emotion, 0),
            mip_opt_out=cfg.mip_opt_out,
        )
        for audio in self._speaker(sentences, params, self._render_rate):
            yield resample(audio, self._render_rate, self.sample_rate)

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        """Mono float32 at `self.sample_rate`: the streamed sentences, back to back."""
        parts = list(self.speak_stream(text, emotion, lang))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
