"""Collapses Whisper's runaway repetition loops in a transcript (Task 10, "improved decoding").

Off-the-shelf Whisper-small loops on 16% of MUCS test clips ("अगर अगर अगर ...", a phrase
repeated until the token limit), and those clips cause half of its WER
(results/2026-10-10/asr_baseline_mucs_hi-en_test.md). This is pure text post-processing, so
it works with every Whisper backend and needs no training:

1. A word or phrase repeated back to back is kept once. Words and 2-3 word phrases need 3
   repeats (Hindi doubles words on purpose: "धीरे धीरे", "बार बार"); longer phrases need 2.
   A partial repeat that ends the text (the loop cut off by the token limit) is dropped too.
2. The result is capped at `MAX_WORDS_PER_S` words per second of audio.
"""

import math

from codemix.text.unicode import strip_punctuation

MAX_PHRASE_WORDS = 12
MAX_WORDS_PER_S = 6.0
MIN_WORD_CAP = 8
_MAX_PASSES = 4


def _min_repeats(n_words: int) -> int:
    return 3 if n_words <= 3 else 2


def _key(word: str) -> str:
    """Compare words without case or punctuation: "हाँ," repeats "हाँ"."""
    return "".join(strip_punctuation(word).split()).lower() or word


def _repeats(keys: list[str], start: int, n: int) -> int:
    phrase, count = keys[start : start + n], 1
    while keys[start + count * n : start + (count + 1) * n] == phrase:
        count += 1
    return count


def _collapse_once(words: list[str]) -> list[str]:
    keys = [_key(w) for w in words]
    out: list[str] = []
    i = 0
    while i < len(words):
        best_n, best_r = 1, 1
        for n in range(1, min(MAX_PHRASE_WORDS, (len(words) - i) // 2) + 1):
            r = _repeats(keys, i, n)
            if r >= _min_repeats(n) and r * n > best_r * best_n:
                best_n, best_r = n, r
        end = i + best_n * best_r
        tail = keys[end:]
        if best_r > 1 and tail and tail == keys[i : i + len(tail)] and len(tail) < best_n:
            end = len(words)
        out.extend(words[i : i + best_n])
        i = end
    return out


def collapse_repeats(text: str) -> str:
    """Keep one occurrence of each runaway repetition (to a fixed point, for nested loops)."""
    words = text.split()
    for _ in range(_MAX_PASSES):
        collapsed = _collapse_once(words)
        if collapsed == words:
            break
        words = collapsed
    return " ".join(words) if words != text.split() else text


def cap_words(text: str, audio_s: float) -> str:
    """At most `MAX_WORDS_PER_S` words per second of audio (never fewer than `MIN_WORD_CAP`)."""
    words = text.split()
    limit = max(MIN_WORD_CAP, math.ceil(MAX_WORDS_PER_S * audio_s))
    return " ".join(words[:limit]) if len(words) > limit else text


def guard_loops(text: str, audio_s: float) -> str:
    return cap_words(collapse_repeats(text), audio_s)
