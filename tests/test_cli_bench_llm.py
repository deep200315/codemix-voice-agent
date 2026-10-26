import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from codemix.cli import app
from codemix.components.llm.mlx_runner import MlxGeneration
from codemix.config.settings import get_settings
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Lang, Speaker
from codemix.domain.llm import Message
from codemix.domain.reply import AgentReply
from codemix.domain.synth import SynthPersona, SynthRow
from codemix.synth.jsonl import write_jsonl

MLX_CONFIG = """\
name: mac
scenario: collections
vad: {kind: stub}
asr: {kind: stub}
llm:
  small: {kind: mlx, max_new_tokens: 50}
retriever:
  kind: stub
  chunks: [{id: p1, text: "Extensions up to 14 days.", source: kb/policy.md}]
tts: {kind: stub}
"""


class FakeRunner:
    """Stands in for a loaded `MlxRunner`: `on` reuses 100 tokens from its second call on."""

    def __init__(self, calls: list[str], name: str = "on", anchor: Any = ("system",)) -> None:
        self.calls = calls
        self.name = name
        self.anchor = anchor
        self.seen = 0

    def with_prefix_cache(self, on: bool, *, anchor: Any = None) -> "FakeRunner":
        one_pass = anchor == ()
        return FakeRunner(self.calls, "one-pass" if one_pass else "on" if on else "off", anchor)

    def generate(
        self, messages: Sequence[Message], max_tokens: int, temperature: float
    ) -> MlxGeneration:
        self.calls.append(f"{self.name}:{max_tokens}")
        reused = 100 if self.name == "on" and self.seen else 0
        self.seen += 1
        ids = (1, 3) if self.name == "one-pass" else (1, 2)
        return MlxGeneration("{}", ids, 400, reused, 300.0 - reused, 500.0)


@pytest.fixture
def rows(tmp_path: Path) -> Path:
    persona = SynthPersona(lang=Lang.HI_EN, english_share=0.4, mood="calm", age_band="26-40")
    out = tmp_path / "rows.jsonl"
    write_jsonl(
        [
            SynthRow(
                template_id="t",
                dialogue_id=f"d{i}",
                scenario="collections",
                persona=persona,
                situation="salary_delay",
                history=(Turn(speaker=Speaker.USER, text="EMI late hogi", lang=Lang.HI_EN),),
                reply=AgentReply(text="Ji."),
            )
            for i in range(3)
        ],
        out,
    )
    return out


def test_bench_llm_times_both_modes(
    tmp_path: Path, rows: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEMIX_SCENARIOS_DIR", str(repo_root / "scenarios"))
    get_settings.cache_clear()
    calls: list[str] = []
    loaded: list[Any] = []

    def load(cfg: Any, prompt: Any) -> FakeRunner:
        loaded.append((cfg, prompt))
        return FakeRunner(calls)

    monkeypatch.setattr("codemix.components.llm.mlx.load_mlx_runner", load)
    config = tmp_path / "mac.yaml"
    config.write_text(MLX_CONFIG, encoding="utf-8")
    result = CliRunner().invoke(
        app, ["bench-llm", "--config", str(config), "--rows", str(rows), "--adapter", "a/b"]
    )
    assert result.exit_code == 0, result.output
    [(cfg, prompt)] = loaded
    assert cfg.prefix_cache is True and cfg.adapter == "a/b" and prompt.scenario.name
    lead = ["off:50", "on:50", "one-pass:50"]
    assert calls == [*lead, *lead, *lead[1:], lead[0], lead[2], *lead[:2]]  # warm-up, rotated
    assert "| on | 200 / 200 |" in result.output and "| off | 300 / 300 |" in result.output
    assert "| 3/3 |" in result.output and "| 0/3 |" in result.output  # vs off
    [saved] = (get_settings().results_dir).glob("*/bench_llm_mac.json")
    modes = json.loads(saved.read_text())["modes"]
    assert [m["same_tokens"] for m in modes] == [3, 3, 0]


def test_bench_llm_needs_the_mlx_backend(repo_root: Path, rows: Path) -> None:
    config = str(repo_root / "configs" / "stub.yaml")
    result = CliRunner().invoke(app, ["bench-llm", "--config", config, "--rows", str(rows)])
    assert result.exit_code != 0 and "mlx backend" in result.output
