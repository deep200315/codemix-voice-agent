"""Sentence-by-sentence synthesis: a reply's first audio goes out before its last is made.

`stream_sentences` gives any backend a `speak_stream` built from its `speak`. The pipeline and
the TTS server consume every voice through `stream_speech`, which falls back to one chunk for a
voice that only has `speak` (a plugin, a test double).
"""

from collections.abc import Iterator

import numpy as np

from codemix.components.tts.chunking import sentence_chunks
from codemix.domain.enums import Emotion, Lang
from codemix.interfaces.tts import TTS

# A run-on sentence longer than this is split at a word boundary, which bounds the wait for
# its audio (Parler needs the same cap for quality: ParlerTTSConfig.max_chars_per_chunk).
MAX_CHARS = 200


def stream_sentences(
    tts: TTS, text: str, emotion: Emotion, lang: Lang, *, max_chars: int = MAX_CHARS
) -> Iterator[np.ndarray]:
    """`tts.speak` once per sentence of `text`, in order; nothing for blank text."""
    for sentence in sentence_chunks(text, max_chars):
        yield tts.speak(sentence, emotion, lang)


def stream_speech(tts: TTS, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
    """`tts.speak_stream`, or the whole text as one chunk from a voice that only has `speak`."""
    speak_stream = getattr(tts, "speak_stream", None)
    if speak_stream is None:
        yield tts.speak(text, emotion, lang)
    else:
        yield from speak_stream(text, emotion, lang)
