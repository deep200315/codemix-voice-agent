from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from codemix.apps.demo.app import build_blocks, build_demo, list_scenarios  # noqa: E402
from codemix.apps.pipeline_cache import PipelineCache  # noqa: E402
from codemix.config.loader import load_pipeline_config  # noqa: E402


def _labels(blocks: "gr.Blocks") -> dict[str, object]:
    return {b.label: b for b in blocks.blocks.values() if getattr(b, "label", None)}


def test_build_demo_with_the_stub_config_for_both_labels(repo_root: Path) -> None:
    stub = repo_root / "configs" / "stub.yaml"
    demo = build_demo({"baseline": stub, "improved": stub}, repo_root / "scenarios")

    assert isinstance(demo, gr.Blocks)
    parts = _labels(demo)
    for label in ("Caller audio", "System", "Scenario", "Agent reply", "Latency per stage"):
        assert label in parts
    system = parts["System"]
    assert isinstance(system, gr.Radio)
    assert [c[1] for c in system.choices] == ["baseline", "improved"]
    scenario = parts["Scenario"]
    assert isinstance(scenario, gr.Dropdown) and scenario.value == "collections"
    mic = parts["Caller audio"]
    assert isinstance(mic, gr.Audio) and set(mic.sources) == {"microphone", "upload"}
    typed = parts["...or type what the caller says (skips speech recognition)"]
    assert isinstance(typed, gr.Textbox)
    handlers = sorted(fn.fn.__name__ for fn in demo.fns.values() if fn.fn is not None)
    # Send, Enter in the text box, stop-recording, New call, and a fresh session per page load.
    assert handlers == ["_new_session", "on_new_call", "on_send", "on_send", "on_send"]


def test_pipelines_load_lazily(repo_root: Path) -> None:
    stub = load_pipeline_config(repo_root / "configs" / "stub.yaml")
    cache = PipelineCache({"baseline": stub, "improved": stub}, repo_root / "scenarios")
    build_blocks(cache, ["collections"])
    assert not cache.is_loaded("baseline") and not cache.is_loaded("improved")


def test_build_demo_validates_inputs(repo_root: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_demo({}, repo_root / "scenarios")
    assert list_scenarios(repo_root / "scenarios") == ["collections", "delivery"]
    assert list_scenarios(tmp_path) == []
