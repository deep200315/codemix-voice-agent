"""Slice tags derived from transcript text."""

from codemix.text.script import script_mix


def mix_tags(text: str) -> tuple[str, ...]:
    """'code_mixed' if the transcript uses more than one script, else 'monolingual'."""
    return ("code_mixed",) if len(script_mix(text)) > 1 else ("monolingual",)
