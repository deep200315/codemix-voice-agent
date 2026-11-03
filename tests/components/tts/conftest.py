import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest


class FakeParlerBackend:
    """Records (text, description) calls; returns 0.1 s of ones per call."""

    def __init__(self, sample_rate: int = 1_000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, str]] = []

    def generate(self, text: str, description: str) -> np.ndarray:
        self.calls.append((text, description))
        return np.ones((1, self.sample_rate // 10), dtype=np.float64)


@pytest.fixture
def fake_backend() -> FakeParlerBackend:
    return FakeParlerBackend()


SAY_LISTING = """\
Aman                en_IN    # Hello! My name is Aman.
Bad News            en_US    # Hello! My name is Bad News.
Geeta               te_IN    # Hello! My name is Geeta.
Lekha               hi_IN    # नमस्ते, मेरा नाम लेखा है।
Rishi (English (India)) en_IN    # Hello! My name is Rishi.
Vani (Tamil (India)) ta_IN    # Hello! My name is Vani.
"""
_EMBEDDED = re.compile(r"\[\[.*?\]\]")


class FakeSayRunner:
    """Stands in for the `say` binary: lists SAY_LISTING; renders 0.1 s of tone per word.

    `file_rate` writes the file at that rate instead of the requested one.
    """

    def __init__(self, listing: str = SAY_LISTING, file_rate: int | None = None) -> None:
        self.listing = listing
        self.file_rate = file_rate
        self.calls: list[list[str]] = []
        self.outputs: list[Path] = []

    def __call__(self, argv: Sequence[str]) -> str:
        import soundfile as sf

        argv = list(argv)
        self.calls.append(argv)
        if argv == ["say", "-v", "?"]:
            return self.listing
        out = Path(argv[argv.index("-o") + 1])
        [fmt] = [a for a in argv if a.startswith("--data-format=")]
        rate = self.file_rate or int(fmt.rpartition("@")[2])
        n_words = len(_EMBEDDED.sub(" ", argv[-1]).split())
        t = np.arange(rate * n_words // 10) / rate
        sf.write(str(out), 0.5 * np.sin(2 * np.pi * 220 * t), rate, subtype="FLOAT")
        self.outputs.append(out)
        return ""

    @property
    def spoken(self) -> list[tuple[str, str]]:
        """(voice, text) per render, text including embedded commands."""
        return [(c[2], c[-1]) for c in self.calls if "-o" in c]


@pytest.fixture
def fake_say() -> FakeSayRunner:
    return FakeSayRunner()


@pytest.fixture
def fake_say_cls() -> type[FakeSayRunner]:
    """For tests that need a custom listing or file rate."""
    return FakeSayRunner
