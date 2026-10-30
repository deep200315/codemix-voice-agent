import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from codemix.components.tts import f5_backend
from codemix.components.tts.f5_backend import (
    CLEAN_CKPT_NAME,
    REF_CACHE_DIR,
    HFIndicF5Backend,
    cfm_key,
    clean_checkpoint,
    clean_ckpt_path,
    load_f5tts,
    pcm16_reference,
)
from codemix.config.stages import F5Reference, IndicF5TTSConfig
from codemix.domain.enums import Lang

sf = pytest.importorskip("soundfile")

TRANSCRIPT = "నమస్కారం, మీరు ఎలా ఉన్నారు"


class FakeF5Model:
    """Stands in for f5_tts.api.F5TTS: records infer() kwargs, prints like f5-tts does."""

    def __init__(self, sample_rate: int = 24_000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[dict[str, Any]] = []

    def infer(self, **kwargs: Any) -> tuple[np.ndarray, int, None]:
        self.calls.append(kwargs)
        print("gen_text 0", kwargs["gen_text"])
        return np.ones(self.sample_rate // 10, dtype=np.float64), self.sample_rate, None


def _clip(path: Path, sr: int = 16_000, channels: int = 2) -> Path:
    """Half a second of a 220 Hz tone as a float WAV, the kind pydub cannot read."""
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.stack([tone] * channels, axis=1), sr, subtype="FLOAT")
    return path


def _cfg(tmp_path: Path, **overrides: Any) -> IndicF5TTSConfig:
    ref = F5Reference(audio=_clip(tmp_path / "refs" / "te.wav"), text=TRANSCRIPT)
    fields: dict[str, Any] = {
        "ckpt": tmp_path / "indicf5" / "model.safetensors",
        "vocab": tmp_path / "indicf5" / "vocab.txt",
        "references": {Lang.TE_EN: ref},
        "device": "cpu",
        "warm_up": False,  # the tests below count model calls; the warm-up has its own test
    }
    return IndicF5TTSConfig(**(fields | overrides))


def _backend(
    monkeypatch: pytest.MonkeyPatch, cfg: IndicF5TTSConfig, model: FakeF5Model | None = None
) -> tuple[HFIndicF5Backend, FakeF5Model]:
    fake = model or FakeF5Model()
    monkeypatch.setattr(f5_backend, "load_f5tts", lambda _: fake)
    return HFIndicF5Backend(cfg), fake


def test_cfm_key_strips_what_transformers_and_torch_compile_added() -> None:
    blocks = "transformer.transformer_blocks.0.attn.to_q.weight"
    assert cfm_key(f"ema_model._orig_mod.{blocks}") == blocks
    assert cfm_key("ema_model.transformer.text_embed.text_embed.weight") == (
        "transformer.text_embed.text_embed.weight"
    )
    assert cfm_key(f"_orig_mod.{blocks}") == blocks
    assert (
        cfm_key("ema_model.transformer._orig_mod.proj_out.weight") == "transformer.proj_out.weight"
    )
    assert cfm_key(blocks) == blocks


def test_cfm_key_drops_the_vocoder_and_the_ema_counters() -> None:
    dropped = ["vocoder.backbone.embed.weight", "ema_model.initted", "ema_model.step", "step"]
    assert [cfm_key(k) for k in dropped] == [None] * len(dropped)


def test_clean_checkpoint_keeps_only_the_cfm_tensors(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    raw = tmp_path / "model.safetensors"
    st.save_file(
        {
            "ema_model._orig_mod.transformer.w": torch.arange(3.0),
            "ema_model.initted": torch.tensor(True),
            "ema_model.step": torch.tensor(7),
            "vocoder.head.weight": torch.ones(2),
        },
        str(raw),
    )
    clean = tmp_path / "out" / CLEAN_CKPT_NAME
    assert clean_checkpoint(raw, clean) == 1
    tensors = st.load_file(str(clean))
    assert list(tensors) == ["transformer.w"] and tensors["transformer.w"].tolist() == [0, 1, 2]
    assert [p.name for p in clean.parent.iterdir()] == [CLEAN_CKPT_NAME]  # no .partial left


def test_pcm16_reference_is_mono_16_bit_and_written_once_per_clip(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "ref.wav", sr=48_000)
    cache = tmp_path / "cache"
    out = pcm16_reference(clip, cache)
    info = sf.info(str(out))
    assert (info.subtype, info.channels, info.samplerate, info.frames) == (
        "PCM_16",
        1,
        48_000,
        24_000,
    )
    written = out.stat().st_mtime_ns
    assert pcm16_reference(clip, cache) == out and out.stat().st_mtime_ns == written
    _clip(clip, sr=24_000)  # the clip changed: a new copy, the old one is not reused
    assert pcm16_reference(clip, cache) != out and len(list(cache.glob("*.wav"))) == 2


def test_clean_checkpoint_and_reference_cache_sit_next_to_the_raw_weights(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert clean_ckpt_path(cfg) == tmp_path / "indicf5" / CLEAN_CKPT_NAME
    explicit = _cfg(tmp_path, clean_ckpt=tmp_path / "elsewhere" / "cfm.safetensors")
    assert clean_ckpt_path(explicit) == tmp_path / "elsewhere" / "cfm.safetensors"


def test_backend_clones_the_reference_with_the_screen_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _cfg(tmp_path)
    backend, model = _backend(monkeypatch, cfg)
    reference = cfg.references[Lang.TE_EN]
    audio = backend.generate("నమస్కారం.", reference)
    assert backend.sample_rate == 24_000
    assert audio.dtype == np.float32 and audio.ndim == 1 and audio.size == 2_400
    [call] = model.calls
    ref_file = Path(call.pop("ref_file"))
    assert ref_file.parent == tmp_path / "indicf5" / REF_CACHE_DIR
    assert sf.info(str(ref_file)).subtype == "PCM_16"
    assert call.pop("show_info")("Converting audio...") is None
    assert call == {
        "ref_text": TRANSCRIPT,
        "gen_text": "నమస్కారం.",
        "nfe_step": 32,
        "cfg_strength": 2.0,
        "speed": 1.0,
        "seed": 0,
        "progress": None,
    }
    assert capsys.readouterr().out == ""  # f5-tts echoes the text; the server log must not


def test_reference_is_converted_once_and_explicit_clean_ckpt_moves_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path, clean_ckpt=tmp_path / "elsewhere" / "cfm.safetensors")
    converted: list[Path] = []
    real = f5_backend.pcm16_reference

    def counted(audio: Path, cache_dir: Path) -> Path:
        converted.append(audio)
        return real(audio, cache_dir)

    monkeypatch.setattr(f5_backend, "pcm16_reference", counted)
    backend, model = _backend(monkeypatch, cfg)  # converts at startup...
    for _ in range(3):
        backend.generate("ఒకటి.", cfg.references[Lang.TE_EN])  # ...and never again
    assert converted == [cfg.references[Lang.TE_EN].audio]
    assert {Path(c["ref_file"]).parent for c in model.calls} == {
        tmp_path / "elsewhere" / REF_CACHE_DIR
    }


def test_a_fixed_seed_repeats_and_no_seed_draws_a_fresh_one_per_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed, fixed_model = _backend(monkeypatch, _cfg(tmp_path, seed=7))
    fresh, fresh_model = _backend(monkeypatch, _cfg(tmp_path, seed=None))
    reference = fixed.cfg.references[Lang.TE_EN]
    for _ in range(3):
        fixed.generate("ఒకటి.", reference)
        fresh.generate("ఒకటి.", reference)
    assert [c["seed"] for c in fixed_model.calls] == [7, 7, 7]
    seeds = [c["seed"] for c in fresh_model.calls]
    assert all(isinstance(s, int) and s >= 0 for s in seeds) and len(set(seeds)) > 1


def test_another_sample_rate_is_resampled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("soxr")
    backend, _ = _backend(monkeypatch, _cfg(tmp_path, sample_rate=16_000))
    audio = backend.generate("ఒకటి.", backend.cfg.references[Lang.TE_EN])
    assert backend.sample_rate == 16_000 and audio.size == 1_600  # 0.1 s from 24 kHz


def _fake_f5_tts(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], types.ModuleType]:
    """f5_tts.api.F5TTS and torchaudio as recording fakes; returns (F5TTS kwargs, torchaudio)."""
    built: dict[str, Any] = {}

    class F5TTS:
        def __init__(self, **kwargs: Any) -> None:
            built.update(kwargs)

    def torchcodec_load(*_: Any, **__: Any) -> Any:
        raise RuntimeError("TorchCodec is required")

    api = types.ModuleType("f5_tts.api")
    api.F5TTS = F5TTS  # type: ignore[attr-defined]
    torchaudio = types.ModuleType("torchaudio")
    torchaudio.load = torchcodec_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "f5_tts", types.ModuleType("f5_tts"))
    monkeypatch.setitem(sys.modules, "f5_tts.api", api)
    monkeypatch.setitem(sys.modules, "torchaudio", torchaudio)
    return built, torchaudio


def test_loader_cleans_once_reads_audio_with_soundfile_and_builds_f5tts_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    built, torchaudio = _fake_f5_tts(monkeypatch)
    cfg = _cfg(tmp_path)
    cfg.ckpt.parent.mkdir(parents=True)
    st.save_file(
        {"ema_model._orig_mod.w": torch.ones(2), "vocoder.v": torch.ones(1)}, str(cfg.ckpt)
    )
    load_f5tts(cfg)
    clean = tmp_path / "indicf5" / CLEAN_CKPT_NAME
    assert built == {
        "model": "F5TTS_Base",
        "ckpt_file": str(clean),
        "vocab_file": str(cfg.vocab),
        "device": "cpu",
    }
    assert list(st.load_file(str(clean))) == ["w"]
    wav, sr = torchaudio.load(str(cfg.references[Lang.TE_EN].audio))
    assert sr == 16_000 and tuple(wav.shape) == (2, 8_000) and wav.dtype == torch.float32

    def no_second_clean(*_: Any) -> int:
        raise AssertionError("the clean checkpoint exists already")

    monkeypatch.setattr(f5_backend, "clean_checkpoint", no_second_clean)
    load_f5tts(cfg)


def test_without_the_extra_building_the_backend_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ("torchaudio", "f5_tts", "f5_tts.api"):
        monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=r"pip install -e '\.\[tts-f5\]'"):
        HFIndicF5Backend(_cfg(tmp_path))


def test_startup_converts_every_reference_and_warms_the_model_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg(tmp_path, warm_up=True)
    _, model = _backend(monkeypatch, cfg)
    assert len(model.calls) == 1 and model.calls[0]["gen_text"] == "నమస్కారం."  # warm-up line
    assert (tmp_path / "indicf5" / REF_CACHE_DIR).is_dir()  # converted at startup, not first use
    missing = _cfg(tmp_path, warm_up=False).model_copy(
        update={"references": {Lang.TE_EN: F5Reference(audio=tmp_path / "nope.wav", text="x")}}
    )
    with pytest.raises(FileNotFoundError):
        _backend(monkeypatch, missing)  # a wrong clip path fails the server start, not a caller


def test_a_reference_over_twelve_seconds_is_refused(tmp_path: Path) -> None:
    import soundfile as sf

    long_clip = tmp_path / "long.wav"
    sf.write(str(long_clip), np.zeros(13 * 16_000, dtype=np.float32), 16_000)
    with pytest.raises(ValueError, match="under 12 s"):
        pcm16_reference(long_clip, tmp_path / "cache")
