from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from codemix.config.loader import load_pipeline_config
from codemix.config.stages import (
    DEEPGRAM_EXPRESSIVITY,
    MAX_KEYTERMS,
    DeepgramASRConfig,
    DeepgramTTSConfig,
)
from codemix.domain.enums import Emotion, Lang


def test_asr_defaults() -> None:
    cfg = DeepgramASRConfig()
    assert (cfg.model, cfg.language, cfg.base_url) == (
        "nova-3",
        "multi",
        "https://api.deepgram.com",
    )
    assert cfg.keyterms == [] and cfg.language_hints == [] and cfg.mip_opt_out


def test_asr_keyterms_are_checked() -> None:
    assert DeepgramASRConfig(keyterms=[" EMI ", "due date"]).keyterms == ["EMI", "due date"]
    with pytest.raises(ValidationError, match=f"at most {MAX_KEYTERMS}"):
        DeepgramASRConfig(keyterms=[f"t{i}" for i in range(MAX_KEYTERMS + 1)])
    with pytest.raises(ValidationError, match="without separators"):
        DeepgramASRConfig(keyterms=["EMI,UPI"])
    with pytest.raises(ValidationError, match="blank"):
        DeepgramASRConfig(keyterms=[" "])


def test_asr_hints_need_the_multilingual_model() -> None:
    assert DeepgramASRConfig(language="multi", language_hints=["te", "en"]).language_hints
    with pytest.raises(ValidationError, match="language: multi"):
        DeepgramASRConfig(language="hi", language_hints=["hi"])


@pytest.mark.parametrize("kind", [DeepgramASRConfig, DeepgramTTSConfig])
def test_base_url_must_be_http(kind: Any) -> None:
    assert kind(base_url="https://api.in.deepgram.com/").base_url == "https://api.in.deepgram.com"
    with pytest.raises(ValidationError, match="https://"):
        kind(base_url="api.deepgram.com")


def test_tts_defaults_are_female_voices_and_a_conservative_dial() -> None:
    cfg = DeepgramTTSConfig()
    assert cfg.voices == {
        Lang.HI_EN: "flux-anjali-hi",
        Lang.TE_EN: "flux-sravani-te",
        Lang.TA_EN: "flux-kavya-ta",
    }
    assert (cfg.sample_rate, cfg.speed, cfg.transport) == (24_000, None, "rest")
    assert cfg.expressivity == DEEPGRAM_EXPRESSIVITY
    assert set(DEEPGRAM_EXPRESSIVITY) == set(Emotion)
    assert all(abs(v) <= 1 for v in DEEPGRAM_EXPRESSIVITY.values())
    assert cfg.transliterate and cfg.loanwords and cfg.spell_remaining and not cfg.romanize


def test_tts_voices_must_be_flux_models() -> None:
    with pytest.raises(ValidationError, match="not a flux"):
        DeepgramTTSConfig(voices={Lang.HI_EN: "aura-2-thalia-en"})
    with pytest.raises(ValidationError, match="at least one"):
        DeepgramTTSConfig(voices={})


@pytest.mark.parametrize("speed", [0.5, 0.95, 1.5])
def test_tts_speed_in_steps(speed: float) -> None:
    assert DeepgramTTSConfig(speed=speed).speed == speed


@pytest.mark.parametrize(("speed", "match"), [(0.93, "0.05 steps"), (1.6, "less than or equal")])
def test_tts_speed_rejected(speed: float, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        DeepgramTTSConfig(speed=speed)


def test_tts_expressivity_range() -> None:
    with pytest.raises(ValidationError, match=r"outside -2\.\.2"):
        DeepgramTTSConfig(expressivity={Emotion.CHEERFUL: 3})


def test_tts_romanize_excludes_the_native_script_steps() -> None:
    with pytest.raises(ValidationError, match="romanize"):
        DeepgramTTSConfig(romanize=True)
    cfg = DeepgramTTSConfig(romanize=True, transliterate=False, loanwords=False)
    assert cfg.romanize


def test_unknown_keys_are_errors() -> None:
    with pytest.raises(ValidationError):
        DeepgramTTSConfig.model_validate({"voice": "flux-sravani-te"})


DEEPGRAM_CONFIGS = [
    "asr_deepgram_nova3_hi",
    "asr_deepgram_nova3_multi",
    "local_best_deepgram",
    "local_demo_te_deepgram",
    *(f"tts_deepgram_{lang}{s}" for lang in ("hi", "te") for s in ("", "_mixed", "_latin")),
]


@pytest.mark.parametrize("name", DEEPGRAM_CONFIGS)
def test_shipped_deepgram_configs_load(repo_root: Path, name: str) -> None:
    cfg = load_pipeline_config(repo_root / "configs" / f"{name}.yaml")
    assert cfg.name == name
    assert "deepgram" in (cfg.asr.kind, cfg.tts.kind)
    assert cfg.llm.small.kind in ("stub", "mlx")  # the LLM stays local
