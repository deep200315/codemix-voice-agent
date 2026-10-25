"""macOS `say` rendering: text with embedded speech commands -> mono float32 audio.

`say` runs through an injectable `Runner` (a fake in tests). It writes LEF32 PCM in a WAVE
file (AIFF cannot hold float samples), read back with soundfile; soxr resamples only if the
file's rate differs from the one requested.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from codemix.audio.io import resample
from codemix.domain.base import DomainModel

Runner = Callable[[Sequence[str]], str]
"""Runs an argv and returns its stdout; raises SayError when the command fails."""

_TIMEOUT_S = 120.0
# "Rishi (English (India)) en_IN    # Hello! My name is Rishi."
_VOICE_LINE = re.compile(r"^(?P<name>\S.*?)\s+(?P<locale>[a-z]{2,3}_[A-Za-z0-9]+)\s+#")
_INSTALL_HINT = "add it in System Settings > Accessibility > Spoken Content > Manage Voices"


class SayError(RuntimeError):
    """`say` failed."""


class SayUnavailableError(SayError):
    """Not on macOS, or no `say` command."""


class VoiceNotFoundError(SayError):
    """The voice is not installed; `say` would silently fall back to the default voice."""


class SayVoice(DomainModel):
    name: str
    locale: str


def voice_key(voice: str) -> str:
    """Case- and locale-insensitive voice id: 'Rishi (English (India))' -> 'rishi'."""
    return voice.split(" (", 1)[0].strip().lower()


def parse_voices(listing: str) -> list[SayVoice]:
    """Parse the output of `say -v '?'`."""
    return [
        SayVoice(name=m["name"], locale=m["locale"])
        for line in listing.splitlines()
        if (m := _VOICE_LINE.match(line))
    ]


def run_command(argv: Sequence[str]) -> str:
    try:
        proc = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=_TIMEOUT_S, check=False
        )
    except FileNotFoundError as e:
        raise SayUnavailableError(f"{argv[0]!r} not found") from e
    except subprocess.TimeoutExpired as e:
        raise SayError(f"{argv[0]} timed out after {_TIMEOUT_S:g} s") from e
    if proc.returncode != 0:
        raise SayError(f"{argv[0]} failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def default_runner(platform: str | None = None) -> Runner:
    """The real `say` command, or a clear error where there is none."""
    platform = platform or sys.platform
    if platform != "darwin":
        raise SayUnavailableError(
            f"tts kind 'say' needs macOS (this is {platform}); use kind 'stub' or 'parler'"
        )
    if shutil.which("say") is None:
        raise SayUnavailableError("the macOS `say` command is not on PATH")
    return run_command


class SayBackend:
    def __init__(self, sample_rate: int, runner: Runner | None = None) -> None:
        self.sample_rate = sample_rate
        self._run = runner or default_runner()
        self._voices: list[SayVoice] | None = None

    def voices(self) -> list[SayVoice]:
        """Installed voices, listed once per backend."""
        if self._voices is None:
            self._voices = parse_voices(self._run(["say", "-v", "?"]))
        return self._voices

    def require_voice(self, name: str) -> SayVoice:
        """The installed voice `name` (case-insensitive, locale suffix optional)."""
        voices = self.voices()
        exact = [v for v in voices if v.name.lower() == name.strip().lower()]
        loose = [v for v in voices if voice_key(v.name) == voice_key(name)]
        if exact or loose:
            return (exact or loose)[0]
        indian = ", ".join(f"{v.name} ({v.locale})" for v in voices if v.locale.endswith("_IN"))
        raise VoiceNotFoundError(
            f"say voice {name!r} is not installed; {_INSTALL_HINT}. "
            f"Installed Indian voices: {indian or 'none'}"
        )

    def synthesize(self, script: str, voice: str) -> np.ndarray:
        """Render `script` (text plus embedded commands) as mono float32 at `sample_rate`."""
        import soundfile as sf

        with tempfile.TemporaryDirectory(prefix="codemix-say-") as tmp:
            out = Path(tmp) / "say.wav"
            self._run(
                [
                    "say",
                    "-v",
                    voice,
                    "-o",
                    str(out),
                    "--file-format=WAVE",
                    f"--data-format=LEF32@{self.sample_rate}",
                    "--",
                    script,
                ]
            )
            audio, file_sr = sf.read(str(out), dtype="float32", always_2d=True)
        return resample(audio.mean(axis=1), int(file_sr), self.sample_rate)
