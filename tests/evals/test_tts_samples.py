from collections import Counter
from pathlib import Path

import pytest

sf = pytest.importorskip("soundfile")

from codemix.components.stubs.tts import StubTTS  # noqa: E402
from codemix.config.stages import StubTTSConfig  # noqa: E402
from codemix.domain.enums import Emotion, Lang  # noqa: E402
from codemix.domain.tts_eval import TtsLine, TtsSampleRow  # noqa: E402
from codemix.evals.stage.tts_samples import load_tts_lines, render_samples  # noqa: E402


def test_render_samples_writes_wavs_and_manifest(tmp_path: Path) -> None:
    lines = [
        TtsLine(id="a", text="आपकी EMI कल due है", emotion=Emotion.FIRM, lang=Lang.HI_EN),
        TtsLine(id="b", text="మీ payment ok", emotion=Emotion.CHEERFUL, lang=Lang.TE_EN),
    ]
    tts = StubTTS(StubTTSConfig(sample_rate=8_000))
    manifest = render_samples(tts, lines, tmp_path / "out", system="improved")

    rows = [TtsSampleRow.model_validate_json(x) for x in manifest.read_text("utf-8").splitlines()]
    assert [r.id for r in rows] == ["a", "b"]
    assert rows[0].system == "improved" and rows[0].emotion is Emotion.FIRM
    assert rows[0].duration_s == pytest.approx(5 * 0.3)
    audio, sr = sf.read(manifest.parent / rows[1].audio_path)
    assert sr == 8_000 and audio.size == rows[1].duration_s * 8_000


def test_collections_line_bank_covers_every_emotion(repo_root: Path) -> None:
    lines = load_tts_lines(repo_root / "scenarios" / "collections" / "eval" / "tts_lines.yaml")
    per_emotion = Counter(line.emotion for line in lines)
    assert set(per_emotion) == set(Emotion)
    assert all(n >= 10 for n in per_emotion.values())
    assert {line.lang for line in lines} == set(Lang)
    assert len({line.id for line in lines}) == len(lines)


def test_delivery_line_bank_covers_every_emotion_and_language(repo_root: Path) -> None:
    lines = load_tts_lines(repo_root / "scenarios" / "delivery" / "eval" / "tts_lines.yaml")
    assert len(lines) == 30
    assert set(Counter(line.emotion for line in lines)) == set(Emotion)
    assert {line.lang for line in lines} == set(Lang)
    assert not any("Priya" in line.text or "EMI" in line.text for line in lines)
