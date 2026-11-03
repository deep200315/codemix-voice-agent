"""Degenerate replies: a phrase on a loop, a few words recycled, or a reply in native script.

A collapsed dialogue model still returns valid JSON whose text breaks no policy, so nothing else
stops the voice from speaking it. From a live Telugu call: "మేన్మీ మేము మేటాం, మేచా మేటాం. ఇటే
మే మే మే." and, with that in the history, "Malli cheppina adi adi, adi adi, adi adi."
The dialogue model writes in Latin letters (its SFT data is romanized Hinglish / Tenglish and
the TTS front end converts it), so a reply mostly in Telugu, Tamil or Devanagari script has
always been gibberish. Messages are quoted back to the model when the turn is regenerated, so
each one says what to write instead.
"""

from collections import Counter

from codemix.domain.enums import ViolationKind
from codemix.domain.reply import AgentReply
from codemix.domain.routing import Violation
from codemix.services.guard.base import GuardContext
from codemix.text.romanize import romanize
from codemix.text.script import Script, token_script
from codemix.text.unicode import lower_latin, nfc, strip_punctuation, strip_zero_width

MAX_PHRASE_WORDS = 3  # longest phrase checked for back-to-back repeats
_EXCERPT_WORDS = 8
_FRESH = "write a fresh, short reply with no repetition"
_ROMANIZED = {
    Script.TELUGU: ("Telugu", "Tenglish"),
    Script.DEVANAGARI: ("Hindi", "Hinglish"),
    Script.TAMIL: ("Tamil", "Tanglish"),
}


def _words(text: str) -> list[str]:
    """Words compared without case, punctuation or zero-width marks: "Adi," is "adi"."""
    return lower_latin(strip_punctuation(strip_zero_width(nfc(text)))).split()


def _run_length(words: list[str], start: int, n: int) -> int:
    """How many times the `n` words at `start` occur back to back from there."""
    phrase, count = words[start : start + n], 1
    while words[start + count * n : start + (count + 1) * n] == phrase:
        count += 1
    return count


class DegenerateCheck:
    kind = ViolationKind.DEGENERATE

    def __init__(
        self,
        *,
        max_repeat: int = 3,
        min_words: int = 6,
        min_distinct: float = 0.5,
        native_script_share: float = 0.5,
    ) -> None:
        self.max_repeat = max_repeat
        self.min_words = min_words
        self.min_distinct = min_distinct
        self.native_script_share = native_script_share

    def check(self, reply: AgentReply, context: GuardContext) -> Violation | None:
        """The first of: mostly native script, a phrase on a loop, too few different words.

        The script check comes first and every quoted phrase is romanized, because the message
        is pasted back into the retry prompt: quoting Telugu script there would hand the model
        the very thing it must not write.
        """
        words = _words(reply.text)
        excerpt = romanize(" ".join(reply.text.split()[:_EXCERPT_WORDS]))
        if script := self._native_script(words):
            lang, mix = _ROMANIZED[script]
            message = (
                f"written in {script.value.capitalize()} script: "
                f"write {lang} words in Latin letters (romanized {mix})"
            )
            return self._violation(message, excerpt)
        if loop := self._loop(words):
            phrase, count = loop
            phrase = romanize(phrase)
            return self._violation(f"repeated '{phrase}' {count} times: {_FRESH}", phrase)
        if self._low_diversity(words):
            message = f"only {len(set(words))} different words in {len(words)}: {_FRESH}"
            return self._violation(message, excerpt)
        return None

    def _loop(self, words: list[str]) -> tuple[str, int] | None:
        """The first phrase of 1-3 words said `max_repeat`+ times in a row, longest first."""
        for start in range(len(words)):
            for n in range(MAX_PHRASE_WORDS, 0, -1):
                if start + n * self.max_repeat > len(words):
                    continue
                if (count := _run_length(words, start, n)) >= self.max_repeat:
                    return " ".join(words[start : start + n]), count
        return None

    def _low_diversity(self, words: list[str]) -> bool:
        """At least `min_words` words, too few of them different."""
        if not words or len(words) < self.min_words:
            return False
        return len(set(words)) / len(words) < self.min_distinct

    def _native_script(self, words: list[str]) -> Script | None:
        """The main native script, when its words are `native_script_share`+ of the reply."""
        scripts = [s for w in words if (s := token_script(w)) is not None]
        native = Counter(s for s in scripts if s in _ROMANIZED)
        if not native or native.total() / len(scripts) < self.native_script_share:
            return None
        return native.most_common(1)[0][0]

    def _violation(self, message: str, evidence: str) -> Violation:
        return Violation(kind=self.kind, message=message, evidence=evidence)
