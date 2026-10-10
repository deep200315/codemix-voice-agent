import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from codemix.domain.asr_eval import AsrReport
from codemix.domain.transcript import Transcript
from codemix.evals.stage.asr import evaluate_asr

# Hand-computed (script-preserving WER after normalize()):
#   r1 5 words, "doonga" != "dunga"                -> 1 substitution
#   r2 4 words, "meri" != "मेरी"                   -> 1 substitution
#   r3 3 words, "ji" missing                        -> 1 deletion
#   3 errors / 12 words = 0.25.
# With for_scoring=True, r1 and r2 match across spellings/scripts -> 1 / 12.
ROWS = [
    ("u1", "kal 500 rupees de dunga", "Kal ₹500 de doonga", ["code_mixed", "clean"]),
    ("u2", "मेरी salary late hai", "meri salary late hai", ["code_mixed", "noisy"]),
    ("u3", "theek hai ji", "theek hai", ["clean"]),
]


class ScriptedASR:
    """Returns pre-set hypotheses in call order."""

    def __init__(self, hyps: list[str]) -> None:
        self._hyps: Iterator[str] = iter(hyps)

    def transcribe(self, audio: np.ndarray, sr: int) -> Transcript:
        return Transcript(text=next(self._hyps), confidence=0.9, audio_ms=1000 * audio.size // sr)


def fake_loader(path: Path, start_s: float | None, end_s: float | None) -> np.ndarray:
    return np.zeros(16_000, dtype=np.float32)  # 1 s


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    path = tmp_path / "manifest.jsonl"
    lines = [
        json.dumps({"id": i, "audio_path": f"{i}.wav", "text": ref, "tags": tags})
        for i, ref, _, tags in ROWS
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def rows() -> list[tuple[str, str, str, list[str]]]:
    return ROWS


@pytest.fixture
def make_asr() -> Callable[[list[str]], ScriptedASR]:
    return ScriptedASR


@pytest.fixture
def loader() -> Callable[[Path, float | None, float | None], np.ndarray]:
    return fake_loader


RunEval = Callable[..., AsrReport]


@pytest.fixture
def run_eval(manifest: Path) -> RunEval:
    """Evaluate the fixture manifest; `hyps` defaults to every row's hypothesis."""

    def run(hyps: list[str] | None = None, **kw: object) -> AsrReport:
        asr = ScriptedASR(hyps if hyps is not None else [h for _, _, h, _ in ROWS])
        return evaluate_asr(asr, manifest, loader=fake_loader, config_name="test", **kw)  # type: ignore[arg-type]

    return run
