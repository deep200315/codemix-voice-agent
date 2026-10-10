from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from codemix.components.rag.embedder import l2_normalize

# One dimension per concept; words from English, romanized Hindi and Devanagari.
CONCEPTS: dict[str, tuple[str, ...]] = {
    "extension": ("extension", "extend", "badha", "aage", "बढ़"),
    "late_fee": ("late", "fee", "penalty", "jurmana", "जुर्माना"),
    "otp": ("otp", "pin", "password"),
}

FIXTURE_KB = """\
<!-- fictional test KB -->
# Policy

## Extension
An EMI can be extended by up to 14 days, once a year.

## Late fee
A late fee of 2% applies after a 3 day grace period.

## OTP
Agents never ask for an OTP or PIN.
"""


class KeywordEmbedder:
    """Fake embedder: counts concept keywords, so tests know exactly what should match."""

    name = "keyword-fake"
    dim = len(CONCEPTS)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = text.lower().replace("?", " ").replace(".", " ").split()
            for col, keys in enumerate(CONCEPTS.values()):
                out[row, col] = sum(any(w.startswith(k) for k in keys) for w in words)
        return l2_normalize(out)


@pytest.fixture
def keyword_embedder() -> KeywordEmbedder:
    return KeywordEmbedder()


MakeScenario = Callable[..., Path]


@pytest.fixture
def make_scenario(tmp_path: Path) -> MakeScenario:
    """Write a minimal scenario pack; returns the scenarios dir."""

    def make(name: str = "demo", docs: dict[str, str] | None = None) -> Path:
        root = tmp_path / "scenarios" / name
        (root / "prompts").mkdir(parents=True)
        (root / "prompts" / "system.md").write_text("test prompt\n", encoding="utf-8")
        (root / "config.yaml").write_text(
            f"name: {name}\ndescription: test\npersona: {{name: P, tone: kind}}\n"
            "allowed_actions: [continue]\n",
            encoding="utf-8",
        )
        (root / "kb").mkdir()
        for stem, text in (docs or {"policy": FIXTURE_KB}).items():
            (root / "kb" / f"{stem}.md").write_text(text, encoding="utf-8")
        return tmp_path / "scenarios"

    return make
