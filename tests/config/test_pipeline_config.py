from pathlib import Path

import pytest
from pydantic import ValidationError

from codemix.config.pipeline import PipelineConfig

BASE = {
    "name": "t",
    "scenario": "collections",
    "vad": {"kind": "stub"},
    "asr": {"kind": "stub"},
    "llm": {"small": {"kind": "stub"}},
    "tts": {"kind": "stub"},
    "retriever": {"kind": "none"},
}


def test_always_small_needs_no_large_model() -> None:
    cfg = PipelineConfig.model_validate({**BASE, "routing": {"kind": "always_small"}})
    assert cfg.llm.large is None


def test_rules_router_requires_large_model() -> None:
    with pytest.raises(ValidationError, match="large"):
        PipelineConfig.model_validate({**BASE, "routing": {"kind": "rules"}})


def test_learned_router_requires_model_path() -> None:
    llm = {"small": {"kind": "stub"}, "large": {"kind": "stub"}}
    with pytest.raises(ValidationError, match="model_path"):
        PipelineConfig.model_validate({**BASE, "llm": llm, "routing": {"kind": "learned"}})


@pytest.mark.parametrize("ratio", [-0.1, 1.5])
def test_canary_ratio_bounded(ratio: float) -> None:
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(
            {**BASE, "routing": {"kind": "always_small"}, "canary_ratio": ratio}
        )


def test_fallback_cap_defaults_to_two_and_can_be_turned_off() -> None:
    def routing(**kw: object) -> dict[str, object]:
        return {**BASE, "routing": {"kind": "always_small", **kw}}

    assert PipelineConfig.model_validate(routing()).routing.max_consecutive_fallbacks == 2
    off = PipelineConfig.model_validate(routing(max_consecutive_fallbacks=None))
    assert off.routing.max_consecutive_fallbacks is None
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(routing(max_consecutive_fallbacks=0))


def test_faiss_retriever_query_form_from_yaml_and_default(repo_root: Path) -> None:
    from codemix.config.loader import load_pipeline_config

    retriever = {"kind": "faiss", "query_form": "fused", "fusion": "max"}
    cfg = PipelineConfig.model_validate({**BASE, "retriever": retriever})
    assert (cfg.retriever.query_form, cfg.retriever.fusion) == ("fused", "max")  # type: ignore[union-attr]
    with pytest.raises(ValidationError, match="query_form"):
        PipelineConfig.model_validate({**BASE, "retriever": {"kind": "faiss", "query_form": "x"}})
    # The shipped configs set no form: they get the measured default, the turn as heard.
    shipped = load_pipeline_config(repo_root / "configs" / "local_best.yaml")
    assert shipped.retriever.query_form == "as_heard"  # type: ignore[union-attr]
