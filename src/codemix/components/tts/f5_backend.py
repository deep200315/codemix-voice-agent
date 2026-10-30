"""IndicF5 through the `f5-tts` package: the [tts-f5] extra, in a venv of its own like Parler's.

The loading path is the one that rendered the measured clips (results/2026-10-30/
tts_female_screen.md). No code from the IndicF5 model repository runs, only its weights:

- The raw ai4bharat/IndicF5 `model.safetensors` was saved through transformers: its keys carry
  `ema_model.` / `_orig_mod.` prefixes and it bundles the vocoder. f5-tts's `load_checkpoint`
  takes the CFM-only state dict instead (vocoder dropped, prefixes stripped, the EMA counters
  `initted` / `step` dropped), which is written once to `clean_ckpt` and reused after that.
- torchaudio >= 2.9 reads audio through torchcodec + ffmpeg, which the Mac mini lacks, so
  `torchaudio.load` is replaced by a soundfile reader, for the whole process.
- f5-tts trims the reference with pydub, which reads PCM WAV without ffmpeg but not float WAV,
  so each reference is re-saved as mono 16-bit PCM under `refs_pcm16/` next to `clean_ckpt`.

F5TTS_Base is the architecture IndicF5 declares (DiT: dim 1024, depth 22, 16 heads; Vocos mel,
24 kHz). The vocoder is f5-tts's own Vocos, charactr/vocos-mel-24khz through huggingface_hub:
fetched on the first load unless it is already in the Hugging Face cache.
Everything that imports f5_tts stays in this module.
"""

import contextlib
import hashlib
import io
import secrets
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from codemix.audio.io import resample
from codemix.components.tts.parler_backend import pick_device
from codemix.config.stages import F5Reference, IndicF5TTSConfig

F5_MODEL = "F5TTS_Base"
CLEAN_CKPT_NAME = "indicf5_cfm_clean.safetensors"
MAX_REFERENCE_S = 12.0  # f5-tts clips longer references and the transcript stops matching
REF_CACHE_DIR = "refs_pcm16"
_EMA_COUNTERS = ("initted", "step")


class F5Backend(Protocol):
    """Text + the reference clip to clone -> waveform. Injected as a fake in tests."""

    sample_rate: int

    def generate(self, text: str, reference: F5Reference) -> np.ndarray: ...


def cfm_key(key: str) -> str | None:
    """The CFM state-dict name of a raw IndicF5 tensor; None for the vocoder and EMA counters."""
    if key.startswith("vocoder."):
        return None
    for prefix in ("ema_model.", "_orig_mod.", "ema_model._orig_mod."):
        key = key.removeprefix(prefix)
    key = key.replace("._orig_mod.", ".")
    return None if key in _EMA_COUNTERS else key


def clean_checkpoint(src: Path, dst: Path) -> int:
    """Write the CFM-only state dict of the raw IndicF5 weights `src` to `dst`; tensors kept."""
    from safetensors.torch import load_file, save_file

    tensors: dict[str, Any] = {}
    for key, tensor in load_file(src).items():
        name = cfm_key(key)
        if name is not None:
            tensors[name] = tensor
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial(dst)
    save_file(tensors, partial)
    partial.replace(dst)  # an interrupted write never leaves a truncated checkpoint behind
    return len(tensors)


def _partial(dst: Path) -> Path:
    """A temp file beside `dst`, unique per writer (two processes may clean at once)."""
    fd, name = tempfile.mkstemp(dir=dst.parent, prefix=f"{dst.name}.", suffix=".partial")
    import os

    os.close(fd)
    return Path(name)


def pcm16_reference(audio: Path, cache_dir: Path) -> Path:
    """`audio` as mono 16-bit PCM WAV in `cache_dir`, written once per clip content."""
    import soundfile as sf

    data = audio.read_bytes()
    out = cache_dir / f"{audio.stem}-{hashlib.sha256(data).hexdigest()[:12]}.wav"
    if not out.is_file():
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        seconds = wav.shape[0] / sr
        if seconds > MAX_REFERENCE_S:  # f5-tts would cut the audio but keep the whole transcript
            raise ValueError(f"{audio}: {seconds:.1f} s; a reference clip must be under 12 s")
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = _partial(out)
        sf.write(str(partial), wav.mean(axis=1), sr, subtype="PCM_16", format="WAV")
        partial.replace(out)
    return out


def _soundfile_load(torch: Any, sf: Any) -> Callable[..., tuple[Any, int]]:
    """A `torchaudio.load` for f5-tts, which only passes a path: (channels, frames) float32."""

    def load(path: Any, *_: Any, **__: Any) -> tuple[Any, int]:
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(wav.T.copy()), int(sr)

    return load


def clean_ckpt_path(cfg: IndicF5TTSConfig) -> Path:
    """`cfg.clean_ckpt`, else indicf5_cfm_clean.safetensors next to the raw checkpoint."""
    return cfg.clean_ckpt or cfg.ckpt.parent / CLEAN_CKPT_NAME


def load_f5tts(cfg: IndicF5TTSConfig) -> Any:
    """f5-tts's F5TTS for `cfg` on its device; writes the CFM-only checkpoint first if missing."""
    try:
        import soundfile as sf
        import torch
        import torchaudio

        torchaudio.load = _soundfile_load(torch, sf)  # before f5-tts can bind the original
        from f5_tts.api import F5TTS
    except ImportError as e:
        hint = "tts kind 'indicf5' needs the tts-f5 extra: pip install -e '.[tts-f5]'"
        raise ImportError(f"{hint} ({e})") from e
    clean = clean_ckpt_path(cfg)
    if not clean.is_file():
        clean_checkpoint(cfg.ckpt, clean)
    device = pick_device(cfg.device, torch)
    extra = {"vocoder_local_path": str(cfg.vocoder)} if cfg.vocoder is not None else {}
    return F5TTS(
        model=F5_MODEL, ckpt_file=str(clean), vocab_file=str(cfg.vocab), device=device, **extra
    )


class HFIndicF5Backend:
    """IndicF5 from local weights, loaded when built; `sample_rate` is `cfg.sample_rate`."""

    def __init__(self, cfg: IndicF5TTSConfig) -> None:
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self._ref_dir = clean_ckpt_path(cfg).parent / REF_CACHE_DIR
        self._refs: dict[Path, Path] = {}
        self._model = load_f5tts(cfg)
        for ref in cfg.references.values():  # fail at startup, not on the first caller
            self._pcm16(ref.audio)
        if cfg.warm_up:  # MPS compiles its kernels on the first call: pay that before serving
            self.generate("నమస్కారం.", next(iter(cfg.references.values())))

    def generate(self, text: str, reference: F5Reference) -> np.ndarray:
        """`text` in the voice of `reference`: mono float32 at `sample_rate`."""
        seed = self.cfg.seed if self.cfg.seed is not None else secrets.randbelow(2**31)
        # f5-tts prints every text it is given; the TTS server keeps replies out of its logs.
        # The redirect swaps the process-wide stdout and f5-tts seeds global RNGs, so one call
        # at a time per process.
        with _INFER_LOCK, contextlib.redirect_stdout(io.StringIO()):
            wav, sr, _ = self._model.infer(
                ref_file=str(self._pcm16(reference.audio)),
                ref_text=reference.text,
                gen_text=text,
                nfe_step=self.cfg.nfe_step,
                cfg_strength=self.cfg.cfg_strength,
                speed=self.cfg.speed,
                seed=seed,
                show_info=_quiet,
                progress=None,
            )
        return resample(np.asarray(wav, dtype=np.float32).reshape(-1), int(sr), self.sample_rate)

    def _pcm16(self, audio: Path) -> Path:
        if audio not in self._refs:
            self._refs[audio] = pcm16_reference(audio, self._ref_dir)
        return self._refs[audio]


_INFER_LOCK = threading.Lock()


def _quiet(*_: object) -> None:
    """f5-tts's `show_info` callback, silenced."""
