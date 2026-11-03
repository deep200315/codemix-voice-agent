"""Language router: which language mix a call is in, re-checked every turn (plan.md §6.1).

Per-turn evidence combines the ASR's language tags with a script and romanized-lexicon check
on the transcript. Text outweighs the tag, because Whisper pinned to `language: hi` (as the
baseline configs are) tags every turn Hindi. The call language is sticky with hysteresis:
it only switches after `hysteresis_turns` consecutive turns that disagree with it.
"""

from codemix.config.routing import LanguageRouterConfig
from codemix.domain.enums import Lang
from codemix.domain.transcript import Transcript
from codemix.text.romanized import is_romanized_indic
from codemix.text.script import Script, script_mix, token_script

ASR_TAG_WEIGHT = 0.5  # a tag counts half as much as a turn written entirely in one language
_SCRIPT_OF: dict[Lang, Script] = {
    Lang.HI_EN: Script.DEVANAGARI,
    Lang.TE_EN: Script.TELUGU,
    Lang.TA_EN: Script.TAMIL,
}


def language_scores(transcript: Transcript) -> dict[Lang, float]:
    """Evidence per language: native-script share + romanized-word share + ASR tag weight."""
    tokens = [tok.strip(".,!?;:'\"()") for tok in transcript.text.split()]
    words = [tok for tok in tokens if token_script(tok) is not None]
    mix = script_mix(transcript.text)
    scores: dict[Lang, float] = {}
    for lang, script in _SCRIPT_OF.items():
        romanized = sum(
            token_script(w) is Script.LATIN and is_romanized_indic(w, lang) for w in words
        )
        lexicon_share = romanized / len(words) if words else 0.0
        tag = ASR_TAG_WEIGHT if lang in transcript.lang_tags else 0.0
        scores[lang] = mix.get(script, 0.0) + lexicon_share + tag
    return scores


def turn_language(transcript: Transcript) -> Lang | None:
    """The language this one turn points to, or None (no evidence, or a tie)."""
    ranked = sorted(language_scores(transcript).items(), key=lambda kv: kv[1], reverse=True)
    (best, top), (_, runner_up) = ranked[0], ranked[1]
    return best if top > 0.0 and top > runner_up else None


class LanguageRouter:
    """Sticky per-call language. Keep one instance per call."""

    def __init__(self, cfg: LanguageRouterConfig, *, initial: Lang | None = None) -> None:
        self.cfg = cfg
        self.current: Lang = initial or cfg.default
        self._pending = 0  # consecutive turns disagreeing with `current`

    def update(self, transcript: Transcript) -> Lang:
        """Fold in one caller turn and return the call language to use for it."""
        vote = turn_language(transcript)
        if vote is None or vote is self.current:
            self._pending = 0  # agreeing or neutral (English, numbers): no switch building up
            return self.current
        self._pending += 1
        if self._pending >= self.cfg.hysteresis_turns:
            self.current, self._pending = vote, 0
        return self.current
