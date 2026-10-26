"""Render TTS clips + a JSONL manifest for the MOS / emotion-agreement study (plan.md §4).

Clips are loudness-matched by default (`audio/loudness.py`), so raters compare voices rather
than volume across systems.
"""

from collections.abc import Callable, Iterable
from pathlib import Path

from codemix.audio.io import write_wav
from codemix.audio.loudness import match_loudness
from codemix.config.loader import load_yaml
from codemix.domain.tts_eval import TtsLine, TtsLineBank, TtsSampleRow
from codemix.interfaces.tts import TTS

MANIFEST_NAME = "manifest.jsonl"


def load_tts_lines(path: str | Path) -> list[TtsLine]:
    """Read an emotion -> lang -> lines YAML (e.g. scenarios/collections/eval/tts_lines.yaml)."""
    return load_yaml(path, TtsLineBank).to_lines()


def render_samples(
    tts: TTS,
    lines: Iterable[TtsLine],
    out_dir: str | Path,
    *,
    system: str = "",
    on_progress: Callable[[int, TtsLine], None] | None = None,
    loudness_match: bool = True,
) -> Path:
    """Synthesize every line to `out_dir/wavs/<id>.wav`; returns the manifest path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / MANIFEST_NAME
    with manifest.open("w", encoding="utf-8") as f:
        for n, line in enumerate(lines, start=1):
            audio = tts.speak(line.text, line.emotion, line.lang)
            if loudness_match:
                audio = match_loudness(audio, tts.sample_rate)
            rel = Path("wavs") / f"{line.id}.wav"
            write_wav(out_dir / rel, audio, tts.sample_rate)
            row = TtsSampleRow(
                id=line.id,
                system=system,
                text=line.text,
                emotion=line.emotion,
                lang=line.lang,
                audio_path=rel,
                sample_rate=tts.sample_rate,
                duration_s=audio.size / tts.sample_rate,
            )
            f.write(row.model_dump_json() + "\n")
            if on_progress is not None:
                on_progress(n, line)
    return manifest
