from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

pytest.importorskip("soundfile")

from codemix.cli import app
from codemix.config.settings import get_settings
from codemix.domain.enums import Emotion, Lang
from codemix.domain.tts_bench import TtsBenchReport
from codemix.domain.tts_eval import TtsLine, TtsSampleRow
from codemix.evals.metrics.pitch import f0_median
from codemix.evals.stage import whisper_roundtrip
from codemix.evals.stage.tts_bench import (
    build_report,
    read_rows,
    render_timed,
    run_tts_bench,
    summarize,
    to_markdown,
)

SR = 16_000
TE, HI, NEUTRAL = Lang.TE_EN, Lang.HI_EN, Emotion.NEUTRAL
LINES = [
    TtsLine(id="neutral-te-en-01", text="మీ next EMI due date.", emotion=NEUTRAL, lang=TE),
    TtsLine(id="neutral-te-en-07", text="Your payment is due.", emotion=NEUTRAL, lang=TE),
    TtsLine(id="neutral-hi-en-01", text="आपकी EMI pending है।", emotion=Emotion.FIRM, lang=HI),
]


def _tone(hz: float, seconds: float, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


class ToneTTS:
    """0.5 s of a 220 Hz tone per sentence; counts calls."""

    sample_rate = SR

    def __init__(self) -> None:
        self.calls = 0

    def speak(self, text: str, emotion: Emotion, lang: Lang) -> np.ndarray:
        return np.concatenate(list(self.speak_stream(text, emotion, lang)))

    def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
        self.calls += 1
        yield np.zeros(0, dtype=np.float32)  # an empty chunk is not first audio
        for _ in text.split("."):
            yield _tone(220, 0.5)


class FakeWhisper:
    """Hears every clip as the reference text of the line it is told about."""

    def __init__(self, heard: dict[Lang, str]) -> None:
        self.heard = heard
        self.calls: list[tuple[int, Lang]] = []

    def __call__(self, audio: np.ndarray, lang: Lang) -> str:
        self.calls.append((audio.size, lang))
        return self.heard[lang]


def test_f0_median_finds_the_pitch_of_a_tone() -> None:
    assert f0_median(_tone(220, 1.0), SR) == pytest.approx(220, rel=0.03)
    assert f0_median(_tone(150, 1.0, 24_000), 24_000) == pytest.approx(150, rel=0.03)
    assert f0_median(np.zeros(SR, dtype=np.float32), SR) is None
    assert f0_median(np.zeros(10, dtype=np.float32), SR) is None


def test_render_timed_measures_first_and_last_chunk() -> None:
    ticks = iter([10.0, 10.25, 11.0])
    out = render_timed(ToneTTS(), LINES[0], clock=lambda: next(ticks))
    assert out.chunks == 2  # "...date." splits into two pieces of text; the empty chunk is dropped
    assert (out.ttfa_ms, out.synth_ms) == (250.0, 1000.0)
    assert out.audio.size == SR


def test_run_renders_scores_and_saves(tmp_path: Path) -> None:
    tts = ToneTTS()
    whisper = FakeWhisper({Lang.TE_EN: "మీ నెక్స్ట్ ఈఎంఐ డ్యూ డేట్", Lang.HI_EN: "aapki emi pending hai"})
    rows = run_tts_bench(tts, LINES, tmp_path, transcribe=whisper, system="tone")
    assert tts.calls == 4  # one warm-up + three lines
    assert [r.id for r in rows] == [line.id for line in LINES]
    first, english, hindi = rows
    assert not first.english and english.english and not hindi.english
    assert first.audio_path == Path("wavs/neutral-te-en-01.wav")
    assert (tmp_path / first.audio_path).exists()
    assert first.f0_median_hz == pytest.approx(220, rel=0.03)
    assert first.rtf is not None and first.duration_s == pytest.approx(1.0)
    assert first.cer_best is not None and first.cer_best <= min(first.cer_latin, first.cer_native)  # type: ignore[type-var]
    assert hindi.cer_latin == 0.0 and hindi.cer_best == 0.0
    assert {lang for _, lang in whisper.calls} == {Lang.TE_EN, Lang.HI_EN}
    assert all(size == SR for size, _ in whisper.calls[:1])  # resampled to 16 kHz: 1 s
    manifest = (tmp_path / "manifest.jsonl").read_text("utf-8").splitlines()
    assert [TtsSampleRow.model_validate_json(m).system for m in manifest] == ["tone"] * 3
    assert list(read_rows(tmp_path)) == [line.id for line in LINES]


def test_resume_keeps_rendered_lines_and_scores_the_unscored(tmp_path: Path) -> None:
    run_tts_bench(ToneTTS(), LINES[:2], tmp_path, warmup=False)  # render only
    tts = ToneTTS()
    whisper = FakeWhisper({Lang.TE_EN: "your payment is due", Lang.HI_EN: "x"})
    rows = run_tts_bench(tts, LINES[:2], tmp_path, transcribe=whisper, resume=True)
    assert tts.calls == 0  # nothing re-rendered, no warm-up either
    assert len(whisper.calls) == 2 and all(r.scored for r in rows)
    assert rows[1].cer_latin == 0.0


def test_summary_slices_and_markdown(tmp_path: Path) -> None:
    whisper = FakeWhisper({Lang.TE_EN: "your payment is due", Lang.HI_EN: "aapki emi pending hai"})
    rows = run_tts_bench(ToneTTS(), LINES, tmp_path, transcribe=whisper, warmup=False)
    names = [s.name for s in summarize(rows)]
    assert names == ["all", "hi-en", "te-en", "te-en code-mixed", "te-en English"]
    report = build_report(
        rows,
        config_name="tone",
        tts_kind="stub",
        tts_config={"kind": "stub"},
        lines_path="lines.yaml",
        run_dir=str(tmp_path),
        whisper_model="whisper-x",
        warmup=False,
    )
    english = next(s for s in report.slices if s.name == "te-en English")
    assert (
        english.n == 1
        and english.cer_best == 0.0
        and english.f0_median_hz == pytest.approx(220, rel=0.03)
    )
    md = to_markdown(report)
    assert "# TTS benchmark: tone (stub)" in md
    assert "| te-en English | 1 | 0.0% |" in md
    assert "no warm-up" in md and "whisper-x" in md
    with pytest.raises(ValueError, match="no lines"):
        build_report([], **{k: v for k, v in report.model_dump().items() if k in _BUILD_ARGS})


_BUILD_ARGS = {
    "config_name",
    "tts_kind",
    "tts_config",
    "lines_path",
    "run_dir",
    "whisper_model",
    "warmup",
}

LINES_YAML = """\
lines:
  neutral:
    te-en:
      - "మీ next EMI due date పదిహేనో తేదీ."
      - "Your last payment was received."
    hi-en:
      - "नमस्ते, मैं Priya बोल रही हूँ।"
"""


def test_cli_eval_tts_writes_results(
    tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = tmp_path / "lines.yaml"
    lines.write_text(LINES_YAML, encoding="utf-8")
    heard: list[Any] = []

    def fake_transcriber(model: str) -> Any:
        heard.append(model)
        return lambda audio, lang: "x"

    monkeypatch.setattr(whisper_roundtrip, "mlx_whisper_transcriber", fake_transcriber)
    out = tmp_path / "run"
    result = CliRunner().invoke(
        app,
        [
            "eval-tts", "--config", str(repo_root / "configs" / "stub.yaml"), "--lines", str(lines),
            "--lang", "te-en", "--ids", "-0[12]$", "--whisper", "tiny", "--out-dir", str(out),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert heard == ["tiny"]
    [json_path] = list(get_settings().results_dir.glob("*/tts_bench_stub.json"))
    report = TtsBenchReport.model_validate_json(json_path.read_text("utf-8"))
    assert [r.id for r in report.rows] == ["neutral-te-en-01", "neutral-te-en-02"]
    assert report.tts_kind == "stub" and report.whisper_model == "tiny"
    assert json_path.with_suffix(".md").exists()
    assert (out / "manifest.jsonl").exists()


def test_cli_voice_override_is_deepgram_only(tmp_path: Path, repo_root: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "eval-tts",
            "--config",
            str(repo_root / "configs" / "stub.yaml"),
            "--voice",
            "flux-ravi-te",
        ],
    )
    assert result.exit_code != 0
    assert "kind: deepgram" in result.output


def test_a_silent_voice_scores_full_error_without_asking_whisper(tmp_path: Path) -> None:
    class Mute(ToneTTS):
        def speak_stream(self, text: str, emotion: Emotion, lang: Lang) -> Iterator[np.ndarray]:
            yield np.zeros(0, dtype=np.float32)

    whisper = FakeWhisper({})
    [row] = run_tts_bench(Mute(), LINES[:1], tmp_path, transcribe=whisper, warmup=False)
    assert whisper.calls == [] and row.chunks == 0 and row.rtf is None
    assert row.cer_best == 1.0 and row.hyp == ""
