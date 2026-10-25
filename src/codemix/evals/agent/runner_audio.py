"""Audio mode (plan.md §7.1): caller text -> TTS -> phone line -> agent ASR -> agent.

Pass an `AudioChannel` to `run_suite(..., mode="audio", channel=...)`; the success-rate drop
from text mode (`report.robustness`) measures how ASR errors propagate through the agent.
"""

import zlib

import numpy as np

from codemix.audio.augment import noise_only, phone_line
from codemix.domain.enums import Emotion
from codemix.domain.evals import MIX_LANG, EvalCase, EvalMode
from codemix.domain.transcript import Transcript
from codemix.evals.agent.channel import NOISE, has_marker, strip_markers
from codemix.interfaces.asr import ASR
from codemix.interfaces.tts import TTS
from codemix.text.normalize import normalize

ASR_SR = 16_000
GAP_S = 1.5  # length of a [silence] / [noise] turn


class AudioChannel:
    def __init__(
        self,
        tts: TTS,
        asr: ASR,
        *,
        snr_db: float | None = 15.0,
        codec: bool = True,
        seed: int = 0,
        noise: np.ndarray | None = None,
        asr_sr: int = ASR_SR,
    ) -> None:
        self.mode: EvalMode = "audio"
        self.tts = tts
        self.asr = asr
        self.snr_db = snr_db
        self.codec = codec
        self.seed = seed
        self.noise = noise  # background clip (e.g. chatter) at the TTS sample rate
        self.asr_sr = asr_sr

    def _seed(self, case: EvalCase, turn: int) -> int:
        return zlib.crc32(f"{self.seed}:{case.id}:{turn}".encode())

    def render(self, text: str, *, case: EvalCase, turn: int) -> np.ndarray:
        """The caller line as heard down the phone, at `asr_sr`."""
        seed = self._seed(case, turn)
        spoken = strip_markers(text)
        if spoken:
            lang = MIX_LANG[case.persona.mix_at(turn)]
            audio = self.tts.speak(spoken, Emotion.NEUTRAL, lang)
            return phone_line(
                audio,
                self.tts.sample_rate,
                snr_db=self.snr_db,
                seed=seed,
                noise=self.noise,
                codec=self.codec,
                out_sr=self.asr_sr,
            )
        n = int(GAP_S * self.asr_sr)
        gap = noise_only(n, seed=seed) if has_marker(text, NOISE) else np.zeros(n, np.float32)
        return phone_line(gap, self.asr_sr, snr_db=None, codec=self.codec, out_sr=self.asr_sr)

    def transmit(self, text: str, *, case: EvalCase, turn: int) -> Transcript:
        heard = self.asr.transcribe(self.render(text, case=case, turn=turn), self.asr_sr)
        # Same post-ASR normalization as the live pipeline.
        return heard.model_copy(update={"text": normalize(heard.text)})
