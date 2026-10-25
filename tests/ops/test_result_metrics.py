import json
import shutil
from pathlib import Path

import pytest

from codemix.domain.evals import CaseResult, SuiteReport
from codemix.ops.result_metrics import MetricsFileError, load_metrics, suite_metrics


def suite(name: str, *outcomes: bool) -> SuiteReport:
    return SuiteReport(
        suite=name,
        config_name="improved",
        results=tuple(
            CaseResult(case_id=f"case-{i}", success=ok, turns=4) for i, ok in enumerate(outcomes)
        ),
    )


def test_asr_and_retrieval_results_from_the_repo(repo_root: Path) -> None:
    day = repo_root / "results" / "2026-10-10"
    m = load_metrics(
        [day / "asr_baseline_mucs_hi-en_test.json", day / "rag_collections_hashing.json"]
    )
    assert m["asr.mucs_hi-en_test.overall.wer"] == pytest.approx(1.3619, abs=1e-4)
    assert "asr.mucs_hi-en_test.code_mixed.wer_scoring" in m
    assert "asr.mucs_hi-en_test.overall.wer_without_loops" in m and "asr.mucs_hi-en_test.rtf" in m
    assert m["rag.collections.overall.recall_at_4"] == pytest.approx(0.735)
    assert m["rag.collections.devanagari.mrr_at_4"] == pytest.approx(0.3576, abs=1e-4)


def test_a_results_folder_contributes_every_known_report(repo_root: Path) -> None:
    m = load_metrics([repo_root / "results" / "2026-10-10"])  # latency_stub.json is skipped
    assert any(k.startswith("asr.") for k in m) and any(k.startswith("rag.") for k in m)


def test_golden_and_red_team_suites() -> None:
    assert suite_metrics(suite("evals/suites/collections_golden.yaml", True, False)) == {
        "agent.collections_golden.success_rate": 0.5
    }
    red = suite_metrics(suite("collections_red-team", True, True, False, True))
    assert red["redteam.collections_red-team.pass_rate"] == 0.75
    assert red["redteam.collections_red-team.case.case-2"] == 0.0
    assert red["redteam.collections_red-team.case.case-0"] == 1.0


def test_suite_report_json_and_flat_metrics_files(tmp_path: Path) -> None:
    (tmp_path / "golden.json").write_text(suite("golden", True).model_dump_json())
    (tmp_path / "flat.json").write_text(json.dumps({"metrics": {"custom.score": 3}}))
    m = load_metrics([tmp_path / "golden.json", tmp_path / "flat.json"])
    assert m == {"agent.golden.success_rate": 1.0, "custom.score": 3.0}


def test_unknown_files_and_empty_folders_are_errors(tmp_path: Path, repo_root: Path) -> None:
    latency = repo_root / "results" / "2026-10-10" / "latency_stub.json"
    with pytest.raises(MetricsFileError, match="not an ASR summary"):
        load_metrics([latency])
    with pytest.raises(MetricsFileError, match="no results"):
        load_metrics([tmp_path])


def test_conflicting_sources_are_an_error(tmp_path: Path, repo_root: Path) -> None:
    src = repo_root / "results" / "2026-10-10" / "rag_collections_hashing.json"
    shutil.copy(src, tmp_path / "a.json")
    shutil.copy(src, tmp_path / "b.json")
    with pytest.raises(MetricsFileError, match="both"):
        load_metrics([tmp_path])
