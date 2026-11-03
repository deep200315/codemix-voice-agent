"""Offline emotive TTS with the built-in macOS voices (Lekha hi_IN, Geeta te_IN, Vani ta_IN).

The baseline TTS alongside Indic Parler-TTS: each Emotion x Lang sets rate, pitch and volume
through `say` embedded commands (say_prosody.yaml), sentences are separated by `[[slnc ms]]`,
and romanized Hindi/Telugu/Tamil words can be written in native script first (`transliterate`).
`speak_stream` renders one sentence per `say` call instead, so the first can play early.
"""

import logging
import re
from collections.abc import Iterator

import numpy as np

from codemix.components.tts.chunking import split_sentences
from codemix.components.tts.say_backend import Runner, SayBackend, VoiceNotFoundError
from codemix.components.tts.say_prosody import SayProsody, load_prosody
from codemix.components.tts.streaming import stream_sentences
from codemix.config.stages import SayTTSConfig
from codemix.domain.enums import Emotion, Lang
from codemix.text.loanwords import spell_loanwords
from codemix.text.native_script import to_native_script

log = logging.getLogger(__name__)

# "[[" in reply text would start an embedded command; keep a single bracket.
_COMMAND_BRACKETS = re.compile(r"\[{2,}|\]{2,}")


class SayTTS:
    def __init__(
        self,
        cfg: SayTTSConfig,
        runner: Runner | None = None,
        prosody: SayProsody | None = None,
    ) -> None:
        self.cfg = cfg
        self.prosody = prosody or load_prosody(cfg.prosody_path)
        self.backend = SayBackend(cfg.sample_rate, runner)
        self.sample_rate = cfg.sample_rate
        self.voices: dict[Lang, str] = {}
        for lang in Lang:
            voice = cfg.voices.get(lang, self.prosody.voices[lang])
            try:
                self.backend.require_voice(voice)  # fail at build time, not mid-call
            except VoiceNotFoundError:
                if not cfg.voices or lang in cfg.voices:
                    raise
                # A config that names its voices needs only those: a hi/te config keeps working
                # on a Mac without the Tamil voice, and speaking Tamil there raises then.
                log.warning("say: no %s voice for %s; that language cannot be spoken", voice, lang)
                continue
            self.voices[lang] = voice

    def _voice(self, lang: Lang) -> str:
        if lang not in self.voices:
            have = ", ".join(f"{k}: {v}" for k, v in self.voices.items())
            raise VoiceNotFoundError(f"no installed say voice for {lang} (have {have})")
        return self.voices[lang]

    def script(self, text: str, emotion: Emotion, lang: Lang) -> str:
        """The exact `say` input: prosody commands, then the sentences with pauses between."""
        sentences = split_sentences(_COMMAND_BRACKETS.sub(lambda m: m.group()[0], text))
        if not sentences:
            return ""
        if self.cfg.transliterate:
            sentences = [to_native_script(s, lang) for s in sentences]
        if self.cfg.loanwords:
            sentences = [spell_loanwords(s, lang) for s in sentences]
        voice = self._voice(lang)
        ms = self.cfg.sentence_silence_ms
        gap = f" [[slnc {ms}]] " if ms and "slnc" in self.prosody.honoured(voice) else " "
        style = self.prosody.style(emotion, lang)
        head = self.prosody.commands(style, voice, rate_scale=self.cfg.rate_scale)
        return f"{head} {gap.join(sentences)}".strip()

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        """Synthesize mono float32 audio at `self.sample_rate`."""
        script = self.script(text, emotion, lang)
        if not script:
            return np.zeros(0, dtype=np.float32)
        return self.backend.synthesize(script, self._voice(lang))

    def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
        """One chunk per sentence; the `[[slnc]]` pauses of `speak` fall between the chunks."""
        return stream_sentences(self, text, emotion, lang)
