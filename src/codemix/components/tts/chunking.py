"""Sentence-level text chunking for TTS: Parler-TTS degrades on long inputs."""

import re

# A terminator (danda, period, ?, !) followed by whitespace or the end. "₹2.5" is not split.
_SENTENCE_END = re.compile(r"(?<=[।.?!])(?:\s+|$)")


def split_sentences(text: str) -> list[str]:
    """Split at "।", ".", "?", "!" boundaries, keeping the punctuation."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _split_words(sentence: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for word in sentence.split():
        if current and len(current) + 1 + len(word) > max_chars:
            chunks.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        chunks.append(current)
    return chunks


def split_text(text: str, max_chars: int) -> list[str]:
    """Greedily pack whole sentences into chunks of at most `max_chars`.

    A sentence longer than the limit is split at word boundaries; a single word longer than
    the limit becomes its own chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    chunks: list[str] = []
    current = ""
    for sentence in split_sentences(text):
        pieces = [sentence] if len(sentence) <= max_chars else _split_words(sentence, max_chars)
        for piece in pieces:
            if current and len(current) + 1 + len(piece) <= max_chars:
                current = f"{current} {piece}"
            else:
                if current:
                    chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks


def sentence_chunks(text: str, max_chars: int) -> list[str]:
    """One chunk per sentence, in order, for synthesis that streams as each sentence is done.

    Unlike `split_text`, short sentences are never packed together: the first sentence's audio
    can go out before the second is synthesized. A sentence over `max_chars` is still split
    at word boundaries.
    """
    return [
        piece for sentence in split_sentences(text) for piece in split_text(sentence, max_chars)
    ]
