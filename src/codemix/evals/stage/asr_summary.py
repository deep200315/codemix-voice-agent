"""Turns a full AsrReport into a committable summary + markdown table."""

from codemix.domain.asr_eval import AsrReport, AsrReportSummary, AsrSliceMetrics
from codemix.evals.metrics.asr_slices import aggregate, split_loops


def summarize_report(report: AsrReport) -> AsrReportSummary:
    utts = list(report.utterances)
    looping, rest = split_loops(utts)
    ref_words = report.overall.errors.ref_words
    clean = aggregate(rest) if rest else report.overall
    return AsrReportSummary(
        config_name=report.config_name,
        model=report.model,
        manifest=report.manifest,
        created_at=report.created_at,
        rtf=report.rtf,
        overall=report.overall,
        slices=report.slices,
        looping_clips=len(looping),
        loop_insertion_share=(
            sum(u.words.insertions for u in looping) / ref_words if ref_words else 0.0
        ),
        wer_without_loops=clean.wer,
        wer_scoring_without_loops=clean.wer_scoring,
    )


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _row(name: str, m: AsrSliceMetrics) -> str:
    e = m.errors
    return (
        f"| {name} | {m.n_utterances} | {m.audio_s / 3600:.2f} h | {_pct(m.wer)} | "
        f"{_pct(m.wer_scoring)} | {_pct(m.cer)} | {e.substitutions}/{e.deletions}/{e.insertions} |"
    )


def to_markdown(s: AsrReportSummary) -> str:
    n = s.overall.n_utterances
    lines = [
        f"### ASR · `{s.config_name}` · `{s.model}`",
        "",
        f"Manifest `{s.manifest}`, {s.created_at:%Y-%m-%d}. RTF {s.rtf:.2f}.",
        "",
        "| Slice | Utts | Audio | WER | Scoring WER | CER | S/D/I |",
        "|---|---|---|---|---|---|---|",
        _row("**all**", s.overall),
        *(_row(t, m) for t, m in s.slices.items()),
        "",
        f"- Looping clips (more inserted words than reference words): {s.looping_clips} "
        f"of {n} ({_pct(s.looping_clips / n if n else 0.0)}), "
        f"contributing {_pct(s.loop_insertion_share)} of WER",
        f"- WER without looping clips: {_pct(s.wer_without_loops)} "
        f"(scoring {_pct(s.wer_scoring_without_loops)})",
        "- Scoring WER maps Devanagari/Telugu/romanized spellings to one key (plan.md Task 2).",
        "",
    ]
    return "\n".join(lines)
