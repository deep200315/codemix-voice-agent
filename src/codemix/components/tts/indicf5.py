"""Zero-shot voice cloning with IndicF5, AI4Bharat's F5-TTS fine-tune (`tts: {kind: indicf5}`).

The voice is cloned from one 6-10 s reference clip and its exact transcript per call language
(`references`), with no training. IndicF5 has no style control, so the emotion is ignored. It
reads Telugu script far better than Latin, so the reply goes through the same front end as
Parler first (`frontend.spoken_form`), then is synthesized one sentence at a time
(`speak_stream`); `speak` joins the sentences with `chunk_silence_ms` of silence.

Measured on the Mac mini (results/2026-10-30/tts_female_screen.md: 20 lines of the Telugu
listening set, 16 Tenglish and 4 English; one seed, nfe 32, cfg 2.0): the clone of OpenSLR SLR66
speaker 06008 (Telugu, female, CC BY-SA 4.0) had a Whisper round-trip CER of 15.7 % and a
NISQA-TTS score of 4.68: the most intelligible voice screened, and second in naturalness only
to Parler's Kavitha (4.78, far less intelligible), at RTF 2.2:
slower than real time (a 4 s sentence takes about 9 s), so it is served behind
`codemix tts-serve` and streamed sentence by sentence. NISQA is a predictor; a listening pass
by a Telugu speaker is still the deciding test.
"""

from collections.abc import Iterator

import numpy as np

from codemix.components.tts.chunking import sentence_chunks
from codemix.components.tts.f5_backend import F5Backend, HFIndicF5Backend
from codemix.components.tts.frontend import spoken_form
from codemix.config.stages import F5Reference, IndicF5TTSConfig
from codemix.domain.enums import Emotion, Lang


class IndicF5TTS:
    """The TTS protocol over an `F5Backend`; HFIndicF5Backend (f5-tts) unless one is given."""

    def __init__(self, cfg: IndicF5TTSConfig, *, backend: F5Backend | None = None) -> None:
        self.cfg = cfg
        self._backend = backend if backend is not None else HFIndicF5Backend(cfg)
        self.sample_rate = self._backend.sample_rate

    def reference(self, lang: Lang) -> F5Reference:
        """The clip cloned for `lang`: its own, else `default_lang`'s, else the first listed."""
        refs = self.cfg.references
        if lang in refs:
            return refs[lang]
        if self.cfg.default_lang is not None:
            return refs[self.cfg.default_lang]
        return next(iter(refs.values()))

    def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
        """Mono float32 at `self.sample_rate`, one chunk per sentence; `emotion` is ignored."""
        cfg = self.cfg
        text = spoken_form(
            text,
            lang,
            transliterate=cfg.transliterate,
            loanwords=cfg.loanwords,
            spell_remaining=cfg.spell_remaining,
        )
        reference = self.reference(lang)
        for chunk in sentence_chunks(text, cfg.max_chars_per_chunk):
            wav = self._backend.generate(chunk, reference)
            yield np.asarray(wav, dtype=np.float32).reshape(-1)

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        """The sentences of `speak_stream`, joined with `chunk_silence_ms` of silence."""
        gap = np.zeros(self.sample_rate * self.cfg.chunk_silence_ms // 1000, dtype=np.float32)
        parts: list[np.ndarray] = []
        for chunk in self.speak_stream(text, emotion, lang):
            if parts:
                parts.append(gap)
            parts.append(chunk)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
