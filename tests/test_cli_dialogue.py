import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from codemix.cli import app
from codemix.config.settings import get_settings
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Emotion, Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.synth import SynthPersona, SynthRow
from codemix.synth.jsonl import write_jsonl

CALLERS = [
    "Late fee kitna lagega agar main 3 din baad pay karun?",
    "Mujhe EMI extension chahiye, salary late hai",
    "Maine already pay kar diya hai UPI se",
]


def _rows(prefix: str, n_templates: int) -> list[SynthRow]:
    return [
        SynthRow(
            template_id=f"{prefix}{t}",
            dialogue_id=f"{prefix}{t}-d",
            scenario="collections",
            persona=SynthPersona(lang=Lang.HI_EN, english_share=0.4, mood="calm", age_band="26-40"),
            situation="salary_delay",
            history=(Turn(speaker=Speaker.USER, text=CALLERS[(t + i) % 3], lang=Lang.HI_EN),),
            reply=AgentReply(
                text="Ji, main samajh sakti hoon. Late fee 3 din ke grace ke baad lagti hai.",
                emotion=Emotion.EMPATHETIC,
                citations=("late_fees#1",),
            ),
        )
        for t in range(n_templates)
        for i in range(2)
    ]


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("CODEMIX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CODEMIX_RESULTS_DIR", str(tmp_path / "results"))
    get_settings.cache_clear()
    write_jsonl(_rows("tr", 10), tmp_path / "train.jsonl")
    # The eval keys rows by <dialogue_id>#<turns>, so give each test row its own dialogue.
    test = _rows("te", 2)
    test = [r.model_copy(update={"dialogue_id": f"{r.dialogue_id}{i}"}) for i, r in enumerate(test)]
    write_jsonl(test, tmp_path / "test.jsonl")
    yield tmp_path
    get_settings.cache_clear()


def test_prep_sft_then_train_dry_run(env: Path, repo_root: Path) -> None:
    runner = CliRunner()
    out = env / "sft"
    prep = runner.invoke(
        app,
        [
            "prep-sft",
            "--train",
            str(env / "train.jsonl"),
            "--test",
            str(env / "test.jsonl"),
            "--out",
            str(out),
            "--embedder",
            "hashing",
            "--scenarios-dir",
            str(repo_root / "scenarios"),
            "--valid-frac",
            "0.2",
        ],
    )
    assert prep.exit_code == 0, prep.output
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["shared_templates"] == 0
    assert {k: v["rows"] for k, v in manifest["splits"].items()} == {
        "train": 16,
        "valid": 4,
        "test": 4,
    }
    assert manifest["source"]["retriever"].startswith("faiss:hashing")
    assert "gold chunk added" in prep.output

    config = env / "lora.yaml"
    config.write_text(
        f"adapter_path: {env / 'adapter'}\nbatch_size: 2\nmax_seq_length: 64\n", "utf-8"
    )
    dry = runner.invoke(
        app, ["train-llm", "--config", str(config), "--data", str(out), "--dry-run"]
    )
    assert dry.exit_code == 0, dry.output
    assert "iters: 16" in dry.output and "-m mlx_lm lora --config" in dry.output
    assert "WARNING: longest example" in dry.output  # 64 tokens can't hold the prompt
    assert (env / "adapter" / "mlx_lora.yaml").is_file()


def test_train_llm_without_data_fails(env: Path, repo_root: Path) -> None:
    config = str(repo_root / "configs" / "train" / "llm_lora_mlx.yaml")
    result = CliRunner().invoke(app, ["train-llm", "--config", config, "--data", str(env / "x")])
    assert result.exit_code == 1 and "prep-sft" in result.output


def test_eval_dialogue_with_stub_config(env: Path, repo_root: Path) -> None:
    config = str(repo_root / "configs" / "stub.yaml")
    rows = str(env / "test.jsonl")
    result = CliRunner().invoke(app, ["eval-dialogue", "--config", config, "--rows", rows])
    assert result.exit_code == 0, result.output
    assert "### Dialogue LLM · `stub`" in result.output and "| all | 4 |" in result.output
    [raw] = (env / "results").glob("*/raw/dialogue_stub.json")
    [short] = (env / "results").glob("*/dialogue_stub.json")
    assert len(json.loads(raw.read_text())["rows"]) == 4
    assert json.loads(short.read_text())["rows"] == []
    assert (env / "results" / "live" / "dialogue_stub.jsonl").is_file()

    bad = CliRunner().invoke(
        app, ["eval-dialogue", "--config", config, "--rows", rows, "--adapter", "x"]
    )
    assert bad.exit_code != 0
