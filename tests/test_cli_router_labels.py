import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.loader import load_pipeline_config
from codemix.config.stages import MlxLLMConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.router_pairs import JudgeJob, JudgeScore, RouterPair
from codemix.domain.synth import SynthPersona, SynthRow
from codemix.synth.jsonl import write_jsonl
from codemix.training.model_jsonl import read_models, write_models
from codemix.training.router_train import read_labels

LARGE_TEXT = "Ji, main samajh sakti hoon. 14 din ka extension ek baar mil sakta hai."
CALLERS = ["Salary late hai, EMI aage kar sakte ho?", "Kitne din ka time milega?"]


def _config(tmp_path: Path, repo_root: Path, name: str, text: str) -> Path:
    cfg = yaml.safe_load((repo_root / "configs" / "stub.yaml").read_text(encoding="utf-8"))
    cfg |= {"name": name, "routing": {"kind": "always_small"}}
    cfg["llm"] = {"small": {"kind": "stub", "reply": {"text": text, "emotion": "empathetic"}}}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _rows(path: Path) -> Path:
    """Three calls, each answered after the first and the second caller turn."""
    rows = []
    for call in range(3):
        history: tuple[Turn, ...] = (Turn(speaker=Speaker.AGENT, text="Namaste, main Priya."),)
        for i, caller in enumerate(CALLERS):
            history += (Turn(speaker=Speaker.USER, text=caller, lang=Lang.HI_EN),)
            rows.append(
                SynthRow(
                    template_id=f"t{call}",
                    dialogue_id=f"t{call}-d",
                    scenario="collections",
                    persona=SynthPersona(
                        lang=Lang.HI_EN, english_share=0.4, mood="calm", age_band="26-40"
                    ),
                    situation="salary_delay",
                    history=history,
                    reply=AgentReply(text="Ji."),
                )
            )
            history += (Turn(speaker=Speaker.AGENT, text=f"Ji, agent turn {i}."),)
    write_jsonl(rows, path)
    return path


def _judge(jobs_dir: Path, scores_dir: Path) -> None:
    for path in sorted(jobs_dir.glob("jobs_*.jsonl")):
        scores = [
            JudgeScore(
                job_id=job.job_id,
                score_a=4.5 if job.a.text == LARGE_TEXT else 2.5,
                score_b=4.5 if job.b.text == LARGE_TEXT else 2.5,
            )
            for job in read_models(path, JudgeJob)
        ]
        write_models(scores, scores_dir / path.name.replace("jobs", "scores"))


def test_pairs_then_jobs_then_ingest(tmp_path: Path, repo_root: Path) -> None:
    runner = CliRunner()
    small = _config(tmp_path, repo_root, "small", "Ji.")
    large = _config(tmp_path, repo_root, "large", LARGE_TEXT)
    rows, pairs = _rows(tmp_path / "test.jsonl"), tmp_path / "router" / "pairs.jsonl"
    args = ["router-pairs", "--small-config", str(small), "--large-config", str(large)]
    args += ["--rows", str(rows), "--out", str(pairs)]

    smoke = runner.invoke(app, [*args, "--limit", "2"])
    assert smoke.exit_code == 0, smoke.output
    assert json.loads(smoke.stdout)["pairs"] == 2
    full = runner.invoke(app, [*args, "--resume", "--no-sequential"])
    assert full.exit_code == 0, full.output
    assert json.loads(full.stdout)["pairs"] == 6
    assert len((tmp_path / "router" / "pairs.progress.jsonl").read_text().splitlines()) == 12
    written = read_models(pairs, RouterPair)
    assert [p.id for p in written][:2] == ["t0-d#2", "t0-d#4"]
    assert all(p.small.text == "Ji." and p.large.text == LARGE_TEXT for p in written)
    assert written[1].features.turn_index == 1

    jobs = tmp_path / "router" / "jobs"
    exported = runner.invoke(app, ["router-jobs", str(pairs), "--out", str(jobs), "--files", "2"])
    assert exported.exit_code == 0, exported.output
    assert exported.stdout.split() == [str(jobs / "jobs_00.jsonl"), str(jobs / "jobs_01.jsonl")]
    assert (jobs / "RUBRIC.md").is_file() and (jobs / "key.json").is_file()

    scores = tmp_path / "router" / "scores"
    _judge(jobs, scores)
    labels = tmp_path / "router" / "router_labels.jsonl"
    ingest = ["router-ingest", str(pairs), "--key", str(jobs / "key.json")]
    ingest += ["--scores", str(scores / "*.jsonl"), "--out", str(labels)]
    result = runner.invoke(app, ingest)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert (summary["labels"], summary["missing"], summary["large_wins"]) == (6, 0, 6)
    assert {(r.small_score, r.large_score) for r in read_labels(labels)} == {(2.5, 4.5)}

    (scores / "scores_01.jsonl").unlink()
    missing = runner.invoke(app, ingest)
    assert missing.exit_code == 1 and "3 missing" in missing.output
    partial = runner.invoke(app, [*ingest, "--allow-missing"])
    assert partial.exit_code == 0 and json.loads(partial.stdout)["missing"] == 3


def test_large_config_is_the_sft_config_with_the_7b_model(repo_root: Path) -> None:
    sft = load_pipeline_config(repo_root / "configs" / "local_mlx_sft.yaml")
    large = load_pipeline_config(repo_root / "configs" / "local_mlx_large.yaml")
    assert large.llm.small == MlxLLMConfig(
        model="models/qwen2.5-7b-instruct-4bit", max_new_tokens=200, temperature=0.3
    )
    assert (large.scenario, large.retriever) == (sft.scenario, sft.retriever)
    assert getattr(large.retriever, "k", None) == 6
