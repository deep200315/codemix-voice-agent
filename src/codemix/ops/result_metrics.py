"""Flattens results JSON files into `{metric: value}` for the promotion gate.

Names carry the eval set, so only like-for-like results are ever compared:

    asr.<manifest>.<slice|overall>.<wer|wer_scoring|cer>, asr.<manifest>.rtf
    rag.<scenario>.<slice|overall>.<recall|hit_rate|mrr>_at_<k>
    agent.<suite>.success_rate
    redteam.<suite>.pass_rate, redteam.<suite>.case.<case id>  (suite name has "red team")
"""

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from codemix.domain.asr_eval import AsrReport, AsrReportSummary
from codemix.domain.evals import SuiteReport
from codemix.domain.rag_eval import RetrievalReport

_REDTEAM = re.compile(r"red[-_ ]?team", re.IGNORECASE)


class MetricsFileError(ValueError):
    """A file holds no metrics the gate understands, or two files disagree."""


def asr_metrics(report: AsrReportSummary | AsrReport) -> dict[str, float]:
    base = f"asr.{Path(report.manifest).stem}"
    out = {f"{base}.rtf": report.rtf}
    for slice_name, m in {"overall": report.overall, **report.slices}.items():
        for key in ("wer", "wer_scoring", "cer"):
            out[f"{base}.{slice_name}.{key}"] = getattr(m, key)
    if isinstance(report, AsrReportSummary):
        out[f"{base}.overall.wer_without_loops"] = report.wer_without_loops
        out[f"{base}.overall.wer_scoring_without_loops"] = report.wer_scoring_without_loops
    return out


def retrieval_metrics(report: RetrievalReport) -> dict[str, float]:
    base, k = f"rag.{report.scenario}", report.k
    out: dict[str, float] = {}
    for slice_name, m in {"overall": report.overall, **report.slices}.items():
        out[f"{base}.{slice_name}.recall_at_{k}"] = m.recall_at_k
        out[f"{base}.{slice_name}.hit_rate_at_{k}"] = m.hit_rate_at_k
        out[f"{base}.{slice_name}.mrr_at_{k}"] = m.mrr
    return out


def suite_metrics(report: SuiteReport) -> dict[str, float]:
    name = Path(report.suite).stem
    if not _REDTEAM.search(name):
        return {f"agent.{name}.success_rate": report.success_rate}
    # Per-case flags: one case newly failing blocks even if another got fixed.
    out = {f"redteam.{name}.pass_rate": report.success_rate}
    out.update({f"redteam.{name}.case.{r.case_id}": float(r.success) for r in report.results})
    return out


_Flatten = Callable[[Any], dict[str, float]]
_PARSERS: tuple[tuple[type[BaseModel], _Flatten], ...] = (
    (AsrReportSummary, asr_metrics),
    (AsrReport, asr_metrics),
    (RetrievalReport, retrieval_metrics),
    (SuiteReport, suite_metrics),
)


def _flat(data: Any) -> dict[str, float] | None:
    """`{"metrics": {name: number}}` or `{name: number}`, e.g. written by a training run."""
    flat = data.get("metrics", data) if isinstance(data, dict) else None
    if not isinstance(flat, dict) or not flat:
        return None
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in flat.values()):
        return None
    return {str(k): float(v) for k, v in flat.items()}


def try_metrics_from_file(path: Path) -> dict[str, float] | None:
    try:
        raw = path.read_bytes()
    except OSError as e:  # missing, a directory, unreadable: bad input, not a crash
        raise MetricsFileError(f"{path}: cannot read ({e.strerror or e})") from e
    for model, flatten in _PARSERS:
        try:
            return flatten(model.model_validate_json(raw))
        except ValidationError:
            continue
    try:
        return _flat(json.loads(raw))
    except ValueError:  # not JSON (or not UTF-8)
        return None


def metrics_from_file(path: Path) -> dict[str, float]:
    found = try_metrics_from_file(path)
    if found is None:
        raise MetricsFileError(
            f"{path}: not an ASR summary, retrieval report, suite report or flat metrics JSON"
        )
    return found


def load_metrics(paths: Iterable[str | Path]) -> dict[str, float]:
    """Merge metrics from files and folders (a folder contributes its known *.json files)."""
    out: dict[str, float] = {}
    source: dict[str, Path] = {}
    for path in map(Path, paths):
        if path.is_dir():
            found = [(f, m) for f in sorted(path.glob("*.json")) if (m := try_metrics_from_file(f))]
            if not found:
                raise MetricsFileError(f"{path}: no results JSON files the gate understands")
        else:
            found = [(path, metrics_from_file(path))]
        for file, metrics in found:
            for name, value in metrics.items():
                if name in source and source[name] != file:
                    raise MetricsFileError(
                        f"{name} is in both {source[name]} and {file}; pass one of them"
                    )
                out[name], source[name] = value, file
    return out
