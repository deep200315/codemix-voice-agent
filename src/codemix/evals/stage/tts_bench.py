"""One benchmark for every voice (`codemix eval-tts`): latency, intelligibility and pitch.

Any TTS stage works (Parler or IndicF5 behind `tts-serve`, Deepgram, the macOS voices), so all
candidates are compared under one protocol, the one of results/2026-10-30/tts_female_screen.md:

- Each line is spoken through `stream_speech`, as the pipeline does: time to first audio is the
  wait for the first chunk (sentence), and the real-time factor is synthesis time over audio.
- The clip is loudness-matched to -20 dBFS (`audio/loudness.py`) and kept under the run folder
  with a `manifest.jsonl`, so a naturalness predictor (NISQA) can score the same clips later.
- Intelligibility: a deterministic Whisper round trip (`whisper_roundtrip.py`), loop-guarded and
  scoring-normalized, as CER against the better of the line as written (English in Latin) and
  its native-script spelling from the production front end.
- Pitch: the median f0 (`metrics/pitch.py`), to see a voice's apparent gender.

Rows are saved after every line (`rows.jsonl`), so a run resumes, and clips rendered on one
machine can be scored on another.
"""

import statistics
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from codemix.audio.io import load_audio, resample, write_wav
from codemix.audio.loudness import match_loudness
from codemix.components.asr.loop_guard import guard_loops
from codemix.components.tts.frontend import spoken_form
from codemix.components.tts.streaming import stream_speech
from codemix.domain.enums import Lang
from codemix.domain.tts_bench import TtsBenchReport, TtsBenchRow, TtsBenchSlice
from codemix.domain.tts_eval import TtsLine, TtsSampleRow
from codemix.evals.metrics.latency import stats
from codemix.evals.metrics.pitch import f0_median
from codemix.evals.metrics.wer import cer
from codemix.evals.stage.tts_samples import MANIFEST_NAME
from codemix.evals.stage.whisper_roundtrip import SAMPLE_RATE, Transcribe
from codemix.interfaces.tts import TTS
from codemix.text.normalize import normalize
from codemix.text.romanize import has_native_script

ROWS_NAME = "rows.jsonl"
TARGET_DBFS = -20.0


@dataclass(frozen=True)
class Rendered:
    audio: np.ndarray
    chunks: int
    ttfa_ms: float
    synth_ms: float


def native_reference(text: str, lang: Lang) -> str:
    """The line spelled as the production front end writes it for an Indic voice."""
    return spoken_form(text, lang, transliterate=True, loanwords=True, spell_remaining=True)


def render_timed(
    tts: TTS, line: TtsLine, *, clock: Callable[[], float] = time.perf_counter
) -> Rendered:
    """Speak `line` chunk by chunk, timing the first non-empty chunk and the last."""
    start = clock()
    first: float | None = None
    parts: list[np.ndarray] = []
    for chunk in stream_speech(tts, line.text, line.emotion, line.lang):
        audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            continue
        if first is None:
            first = clock()
        parts.append(audio)
    end = clock()
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return Rendered(
        audio=audio,
        chunks=len(parts),
        ttfa_ms=1000 * ((first if first is not None else end) - start),
        synth_ms=1000 * (end - start),
    )


def _cer(ref: str, hyp: str) -> float | None:
    return round(cer([ref], [hyp]), 4) if ref.strip() else None


def score_clip(
    audio: np.ndarray, sr: int, row: TtsBenchRow, transcribe: Transcribe
) -> dict[str, Any]:
    """The round-trip fields of `row` for its (loudness-matched) clip."""
    a16 = resample(audio, sr, SAMPLE_RATE)
    raw = transcribe(a16, row.lang) if a16.size else ""  # a voice that said nothing
    hyp = normalize(guard_loops(raw.strip(), a16.size / SAMPLE_RATE), for_scoring=True)
    latin = _cer(normalize(row.text, for_scoring=True), hyp)
    native = _cer(normalize(row.reference_native, for_scoring=True), hyp)
    known = [c for c in (latin, native) if c is not None]
    return {
        "hyp": hyp,
        "cer_latin": latin,
        "cer_native": native,
        "cer_best": min(known) if known else None,
    }


def bench_row(
    line: TtsLine, rendered: Rendered, audio: np.ndarray, sample_rate: int, audio_path: Path
) -> TtsBenchRow:
    """The rendered fields of a line's row; `audio` is the clip as saved (loudness-matched)."""
    duration = audio.size / sample_rate
    return TtsBenchRow(
        id=line.id,
        emotion=line.emotion,
        lang=line.lang,
        english=not has_native_script(line.text),
        text=line.text,
        reference_native=native_reference(line.text, line.lang),
        audio_path=audio_path,
        sample_rate=sample_rate,
        duration_s=round(duration, 3),
        chunks=rendered.chunks,
        ttfa_ms=round(rendered.ttfa_ms, 1),
        synth_ms=round(rendered.synth_ms, 1),
        rtf=round(rendered.synth_ms / 1000 / duration, 3) if duration else None,
        f0_median_hz=f0_median(audio, sample_rate),
    )


def read_rows(run_dir: str | Path) -> dict[str, TtsBenchRow]:
    """The rows a previous run saved, by line id; none if it never ran."""
    path = Path(run_dir) / ROWS_NAME
    if not path.exists():
        return {}
    rows = [TtsBenchRow.model_validate_json(t) for t in path.read_text("utf-8").splitlines() if t]
    return {r.id: r for r in rows}


def _save(run_dir: Path, rows: Sequence[TtsBenchRow], system: str) -> None:
    (run_dir / ROWS_NAME).write_text(
        "".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8"
    )
    manifest = (
        TtsSampleRow(
            id=r.id,
            system=system,
            text=r.text,
            emotion=r.emotion,
            lang=r.lang,
            audio_path=r.audio_path,
            sample_rate=r.sample_rate,
            duration_s=r.duration_s,
        ).model_dump_json()
        + "\n"
        for r in rows
    )
    (run_dir / MANIFEST_NAME).write_text("".join(manifest), encoding="utf-8")


def run_tts_bench(
    tts: TTS,
    lines: Sequence[TtsLine],
    run_dir: str | Path,
    *,
    transcribe: Transcribe | None = None,
    resume: bool = False,
    warmup: bool = True,
    system: str = "",
    clock: Callable[[], float] = time.perf_counter,
    on_row: Callable[[int, TtsBenchRow], None] | None = None,
) -> list[TtsBenchRow]:
    """Render (and, with `transcribe`, score) every line; rows in `lines` order.

    `resume` keeps the rows `run_dir` already holds and only scores those not yet scored.
    `warmup` speaks the first line once, unrecorded, before anything is timed: the first call
    pays for model loading or a TLS handshake that a running agent has already paid.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    done = read_rows(run_dir) if resume else {}
    todo = [line for line in lines if line.id not in done]
    if warmup and todo:
        for _ in stream_speech(tts, todo[0].text, todo[0].emotion, todo[0].lang):
            pass
    rows = dict(done)

    def save() -> list[TtsBenchRow]:
        ordered = [rows[line.id] for line in lines if line.id in rows]
        _save(run_dir, ordered, system)
        return ordered

    for n, line in enumerate(lines, start=1):
        row = rows.get(line.id)
        audio: np.ndarray | None = None
        if row is None:
            rendered = render_timed(tts, line, clock=clock)
            audio = rendered.audio
            if audio.size:
                audio = match_loudness(audio, tts.sample_rate, target_dbfs=TARGET_DBFS)
            rel = Path("wavs") / f"{line.id}.wav"
            write_wav(run_dir / rel, audio, tts.sample_rate)
            row = bench_row(line, rendered, audio, tts.sample_rate, rel)
        if transcribe is not None and not row.scored:
            if audio is None:
                audio = load_audio(run_dir / row.audio_path, sr=row.sample_rate)
            row = row.model_copy(update=score_clip(audio, row.sample_rate, row, transcribe))
        rows[line.id] = row
        save()
        if on_row is not None:
            on_row(n, row)
    return save()


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _slice(name: str, rows: Sequence[TtsBenchRow]) -> TtsBenchSlice:
    scored = [r for r in rows if r.scored]
    f0 = [r.f0_median_hz for r in rows if r.f0_median_hz is not None]
    ttfa = stats([r.ttfa_ms for r in rows])
    assert ttfa is not None  # rows is never empty
    return TtsBenchSlice(
        name=name,
        n=len(rows),
        n_scored=len(scored),
        cer_best=_mean([r.cer_best for r in scored if r.cer_best is not None]),
        cer_latin=_mean([r.cer_latin for r in scored if r.cer_latin is not None]),
        cer_native=_mean([r.cer_native for r in scored if r.cer_native is not None]),
        f0_median_hz=round(statistics.median(f0), 1) if f0 else None,
        ttfa=ttfa,
        rtf_mean=_mean([r.rtf for r in rows if r.rtf is not None]),
    )


def _groups(rows: Sequence[TtsBenchRow]) -> Iterator[tuple[str, list[TtsBenchRow]]]:
    yield "all", list(rows)
    langs = sorted({r.lang for r in rows})
    for lang in langs:
        in_lang = [r for r in rows if r.lang is lang]
        if len(langs) > 1:
            yield str(lang), in_lang
        mixed = [r for r in in_lang if not r.english]
        english = [r for r in in_lang if r.english]
        if mixed and english:
            yield f"{lang} code-mixed", mixed
            yield f"{lang} English", english


def summarize(rows: Sequence[TtsBenchRow]) -> tuple[TtsBenchSlice, ...]:
    return tuple(_slice(name, group) for name, group in _groups(rows) if group)


def build_report(
    rows: Sequence[TtsBenchRow],
    *,
    config_name: str,
    tts_kind: str,
    tts_config: dict[str, Any],
    lines_path: str,
    run_dir: str,
    whisper_model: str | None,
    warmup: bool,
    voice: str | None = None,
) -> TtsBenchReport:
    if not rows:
        raise ValueError("no lines were rendered")
    return TtsBenchReport(
        config_name=config_name,
        tts_kind=tts_kind,
        tts_config=tts_config,
        voice=voice,
        lines_path=lines_path,
        run_dir=run_dir,
        whisper_model=whisper_model,
        warmup=warmup,
        created_at=datetime.now(UTC),
        slices=summarize(rows),
        rows=tuple(rows),
    )


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def _num(x: float | None, fmt: str = ".0f") -> str:
    return "-" if x is None else format(x, fmt)


def to_markdown(report: TtsBenchReport) -> str:
    voice = f", voice `{report.voice}`" if report.voice else ""
    scorer = (
        f"Whisper `{report.whisper_model}` round trip (greedy, no fallback), CER after "
        "scoring normalization against the better of the line as written and its "
        "native-script spelling"
        if report.whisper_model
        else "not scored (rendered only)"
    )
    out = [
        f"# TTS benchmark: {report.config_name} ({report.tts_kind}{voice})",
        "",
        f"- Lines: `{report.lines_path}` ({len(report.rows)}); clips loudness-matched to "
        f"{TARGET_DBFS:g} dBFS in `{report.run_dir}` (`{MANIFEST_NAME}` for NISQA).",
        f"- Intelligibility: {scorer}.",
        "- Time to first audio: call to the first streamed chunk"
        + (", after one unrecorded warm-up line." if report.warmup else ", no warm-up."),
        f"- Run {report.created_at:%Y-%m-%d %H:%M} UTC.",
        "",
        "| slice | lines | CER best | CER vs written | CER vs native | f0 median Hz "
        "| TTFA p50 ms | TTFA p95 ms | RTF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.slices:
        out.append(
            f"| {s.name} | {s.n} | {_pct(s.cer_best)} | {_pct(s.cer_latin)} "
            f"| {_pct(s.cer_native)} | {_num(s.f0_median_hz)} | {s.ttfa.p50_ms:.0f} "
            f"| {s.ttfa.p95_ms:.0f} | {_num(s.rtf_mean, '.2f')} |"
        )
    out += [
        "",
        "| line | CER best | TTFA ms | RTF | f0 Hz | Whisper heard |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in report.rows:
        heard = (r.hyp or "").replace("|", "/")
        heard = heard if len(heard) <= 70 else heard[:69] + "…"
        out.append(
            f"| {r.id} | {_pct(r.cer_best)} | {r.ttfa_ms:.0f} | {_num(r.rtf, '.2f')} "
            f"| {_num(r.f0_median_hz)} | {heard or '-'} |"
        )
    return "\n".join(out) + "\n"
