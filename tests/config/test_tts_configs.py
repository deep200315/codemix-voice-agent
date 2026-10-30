from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from codemix.config.loader import load_pipeline_config
from codemix.config.pipeline import PipelineConfig
from codemix.config.stages import F5Reference, IndicF5TTSConfig, RemoteTTSConfig
from codemix.domain.enums import Lang

TE = {"audio": "refs/te.wav", "text": "నమస్కారం"}
WEIGHTS = {"ckpt": "models/indicf5/model.safetensors", "vocab": "models/indicf5/vocab.txt"}


def _indicf5(**fields: Any) -> IndicF5TTSConfig:
    return IndicF5TTSConfig.model_validate({**WEIGHTS, "references": {"te-en": TE}, **fields})


def test_indicf5_defaults_match_the_measured_screen() -> None:
    cfg = _indicf5()
    assert (cfg.nfe_step, cfg.cfg_strength, cfg.speed, cfg.seed) == (32, 2.0, 1.0, 0)
    assert cfg.sample_rate == 24_000 and cfg.device == "auto" and cfg.clean_ckpt is None
    assert cfg.transliterate and cfg.loanwords and cfg.spell_remaining  # Parler's front end
    assert cfg.references == {Lang.TE_EN: F5Reference(audio=Path("refs/te.wav"), text="నమస్కారం")}


def test_indicf5_needs_at_least_one_reference() -> None:
    with pytest.raises(ValidationError, match="at least one clip"):
        _indicf5(references={})
    with pytest.raises(ValidationError, match="references"):
        IndicF5TTSConfig.model_validate(WEIGHTS)


def test_indicf5_default_lang_must_have_a_reference() -> None:
    with pytest.raises(ValidationError, match="default_lang hi-en has no reference"):
        _indicf5(default_lang="hi-en")
    assert _indicf5(default_lang="te-en").default_lang is Lang.TE_EN


def test_indicf5_reference_needs_its_transcript() -> None:
    with pytest.raises(ValidationError, match="text"):
        _indicf5(references={"te-en": {"audio": "refs/te.wav", "text": "  "}})
    with pytest.raises(ValidationError, match="text"):
        _indicf5(references={"te-en": {"audio": "refs/te.wav"}})


@pytest.mark.parametrize(
    "bad", [{"nfe_step": 3}, {"speed": 0.0}, {"seed": -1}, {"device": "tpu"}, {"model": "x"}]
)
def test_indicf5_rejects_out_of_range_settings_and_unknown_keys(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _indicf5(**bad)


def test_indicf5_seed_none_is_allowed() -> None:
    assert _indicf5(seed=None).seed is None


def test_the_voice_config_loads_without_the_weights(repo_root: Path) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / "voice_indicf5_te.yaml")
    assert cfg.name == "voice_indicf5_te" and cfg.description
    assert {cfg.vad.kind, cfg.asr.kind, cfg.llm.small.kind, cfg.retriever.kind} == {"stub"}
    tts = cfg.tts
    assert isinstance(tts, IndicF5TTSConfig)
    assert tts.ckpt == Path("models/indicf5/model.safetensors")
    assert tts.vocab == Path("models/indicf5/vocab.txt")
    assert tts.default_lang is Lang.TE_EN and tts.device == "mps"
    assert list(tts.references) == [Lang.TE_EN]
    reference = tts.references[Lang.TE_EN]
    assert reference.audio == Path("models/indicf5/refs/tef_06008_00983786389.wav")
    assert reference.text.startswith("వీరఘట్టం") and reference.text.endswith("మండలము")
    assert cfg.routing.language.default is Lang.TE_EN


def test_the_voice_config_carries_the_reference_attribution(repo_root: Path) -> None:
    text = (repo_root / "configs" / "voice_indicf5_te.yaml").read_text(encoding="utf-8")
    for needle in ("OpenSLR SLR66", "Copyright 2018, 2019 Google, Inc.", "CC BY-SA 4.0"):
        assert needle in text
    assert "https://www.openslr.org/66/" in text and "re-saved as 16-bit PCM" in text


def test_the_f5_demo_is_the_parler_demo_with_the_clone_on_port_8791(repo_root: Path) -> None:
    f5 = load_pipeline_config(repo_root / "configs" / "local_demo_te_f5.yaml")
    parler = load_pipeline_config(repo_root / "configs" / "local_demo_te_parler.yaml")
    assert f5.name == "local_demo_te_f5" and "IndicF5" in f5.description
    assert f5.tts == RemoteTTSConfig(base_url="http://127.0.0.1:8791", sample_rate=24_000)
    same: PipelineConfig = f5.model_copy(
        update={"name": parler.name, "description": parler.description, "tts": parler.tts}
    )
    assert same == parler
