"""English loanwords -> Telugu / Devanagari spellings, for the Indic TTS voices.

The dialogue LLM writes code-mixed text with English words in Latin ("payment", "EMI"). Indic
Parler-TTS and IndicF5 read those far better when they are spelled the way an Indian-English
speaker says them (payment -> పేమెంట్): on the 2026-10-30 study this lifted the Telugu voice by
about half a MOS point and halved the round-trip CER (results/2026-10-30/tts_candidates_te.md).

The lexicon (`lexicons/loanwords.tsv`: word, te, hi, kind, note) covers every English word,
acronym and name in the agent's data (2,153 entries). It is applied AFTER `native_script`
turned romanized Hindi/Telugu words into their script, so only genuinely English tokens are
left in Latin by then; a token the lexicon does not know stays as it is (and is counted, so a
later pass can add it). Acronyms match case-sensitively ("EMI" -> ఈఎంఐ, read letter by
letter); words and names match case-insensitively.
"""

import csv
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from codemix.domain.enums import Lang

log = logging.getLogger(__name__)

LOANWORDS_PATH = Path(__file__).with_name("lexicons") / "loanwords.tsv"
_COLUMN = {Lang.TE_EN: "te", Lang.HI_EN: "hi"}

# Leading punctuation, one ASCII token (letters, internal hyphens / apostrophes), trailing
# punctuation: "payment," -> ("", "payment", ","); "auto-debit" and "don't" are one token.
_TOKEN = re.compile(r"^([^\w]*)([A-Za-z]+(?:['\-][A-Za-z]+)*)([^\w]*)$")


@dataclass(frozen=True)
class Loanwords:
    """Spellings per kind; `words` holds words and names (lowercase keys), `acronyms` exact."""

    words: dict[str, dict[Lang, str]]
    acronyms: dict[str, dict[Lang, str]]

    def __len__(self) -> int:
        return len(self.words) + len(self.acronyms)

    def spelling(self, token: str, lang: Lang) -> str | None:
        """The native-script spelling of one Latin token, or None when the lexicon lacks it."""
        if _is_acronym(token):
            hit = self.acronyms.get(token)
            return hit[lang] if hit else None
        hit = self.words.get(token.lower())
        return hit[lang] if hit else None


@dataclass
class SpellStats:
    """What `spell_loanwords` did to one text: for logs and the TTS trace."""

    converted: int = 0
    missed: list[str] = field(default_factory=list)


def _is_acronym(token: str) -> bool:
    return len(token) > 1 and token.isupper()


def load_loanwords(path: str | Path | None = None) -> Loanwords:
    """Read a loanword TSV (word, te, hi, kind, ...); validates scripts and duplicates."""
    words: dict[str, dict[Lang, str]] = {}
    acronyms: dict[str, dict[Lang, str]] = {}
    with Path(path or LOANWORDS_PATH).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            spellings = {Lang.TE_EN: row["te"].strip(), Lang.HI_EN: row["hi"].strip()}
            if not all(spellings.values()):
                raise ValueError(f"loanword {row['word']!r} is missing a spelling")
            target = acronyms if row["kind"] == "acronym" else words
            key = row["word"] if row["kind"] == "acronym" else row["word"].lower()
            if key in target:
                raise ValueError(f"duplicate loanword {key!r}")
            target[key] = spellings
    return Loanwords(words=words, acronyms=acronyms)


@lru_cache(maxsize=4)
def _cached(path: str) -> Loanwords:
    return load_loanwords(path)


def default_loanwords() -> Loanwords:
    return _cached(str(LOANWORDS_PATH))


def spell_loanwords(
    text: str,
    lang: Lang,
    lexicon: Loanwords | None = None,
    *,
    stats: SpellStats | None = None,
) -> str:
    """Write the Latin tokens of `text` the lexicon knows in `lang`'s script; keep the rest.

    Whitespace and punctuation are preserved. Tokens with digits ("18th", "₹500") are left to
    the number module; all-caps acronyms use their letter-by-letter spelling.
    """
    lexicon = lexicon or default_loanwords()
    if lang not in _COLUMN:
        return text
    out: list[str] = []
    for part in re.split(r"(\s+)", text):
        match = _TOKEN.match(part) if part and not part.isspace() else None
        if match is None:
            out.append(part)
            continue
        lead, token, trail = match.groups()
        native = lexicon.spelling(token, lang)
        if native is None:
            if stats is not None:
                stats.missed.append(token)
            out.append(part)
            continue
        if stats is not None:
            stats.converted += 1
        out.append(f"{lead}{native}{trail}")
    if stats is not None and stats.missed:
        log.debug("loanwords not in the lexicon (%s): %s", lang, " ".join(stats.missed))
    return "".join(out)
