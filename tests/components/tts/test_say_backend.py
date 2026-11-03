import shutil
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from codemix.components.tts import say_backend
from codemix.components.tts.say_backend import (
    SayBackend,
    SayError,
    SayUnavailableError,
    VoiceNotFoundError,
    default_runner,
    parse_voices,
    run_command,
    voice_key,
)

pytest.importorskip("soundfile")


def test_parse_voices_handles_multiword_and_parenthesised_names(fake_say: Any) -> None:
    voices = {v.name: v.locale for v in parse_voices(fake_say.listing)}
    assert voices == {
        "Aman": "en_IN",
        "Bad News": "en_US",
        "Geeta": "te_IN",
        "Lekha": "hi_IN",
        "Rishi (English (India))": "en_IN",
        "Vani (Tamil (India))": "ta_IN",
    }


def test_voice_key_drops_case_and_the_locale_suffix() -> None:
    assert voice_key("Rishi (English (India))") == voice_key(" rishi ") == "rishi"


def test_voice_lookup_ignores_case_and_the_locale_suffix(fake_say: Any) -> None:
    backend = SayBackend(16_000, runner=fake_say)
    assert backend.require_voice("lekha").name == "Lekha"
    assert backend.require_voice("Rishi").name == "Rishi (English (India))"


def test_missing_voice_is_a_clear_error(fake_say: Any) -> None:
    # `say -v <unknown>` silently falls back to the default voice, so this must be checked.
    backend = SayBackend(16_000, runner=fake_say)
    with pytest.raises(VoiceNotFoundError, match=r"'Kiyara'.*Manage Voices.*Lekha \(hi_IN\)"):
        backend.require_voice("Kiyara")


def test_voice_listing_is_cached(fake_say: Any) -> None:
    backend = SayBackend(16_000, runner=fake_say)
    backend.require_voice("Lekha")
    backend.require_voice("Geeta")
    assert fake_say.calls == [["say", "-v", "?"]]


def test_synthesize_returns_float32_mono_and_cleans_up(fake_say: Any) -> None:
    audio = SayBackend(16_000, runner=fake_say).synthesize("[[rate 150]] Namaste ji.", "Lekha")
    [argv] = fake_say.calls
    assert argv[:3] == ["say", "-v", "Lekha"]
    assert argv[-2:] == ["--", "[[rate 150]] Namaste ji."]
    assert {"--file-format=WAVE", "--data-format=LEF32@16000"} <= set(argv)
    assert audio.dtype == np.float32 and audio.ndim == 1 and audio.size == 3_200
    [out] = fake_say.outputs
    assert not out.exists() and not out.parent.exists()


def test_output_at_another_rate_is_resampled(fake_say_cls: Any) -> None:
    pytest.importorskip("soxr")
    fake = fake_say_cls(file_rate=22_050)
    audio = SayBackend(16_000, runner=fake).synthesize("Namaste ji.", "Lekha")
    assert audio.dtype == np.float32 and abs(audio.size - 3_200) <= 2


def test_failed_render_still_removes_the_temp_dir(fake_say: Any) -> None:
    def failing(argv: Sequence[str]) -> str:
        fake_say(argv)
        raise SayError("say failed (exit 1): fmt?")

    with pytest.raises(SayError, match="fmt"):
        SayBackend(16_000, runner=failing).synthesize("Namaste.", "Lekha")
    assert not fake_say.outputs[0].parent.exists()


def test_off_macos_is_a_clear_error() -> None:
    with pytest.raises(SayUnavailableError, match="needs macOS"):
        default_runner(platform="linux")


def test_missing_say_binary_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(SayUnavailableError, match="not on PATH"):
        default_runner(platform="darwin")


def test_backend_uses_the_default_runner_when_none_is_given(
    monkeypatch: pytest.MonkeyPatch, fake_say: Any
) -> None:
    monkeypatch.setattr(say_backend, "default_runner", lambda: fake_say)
    assert SayBackend(16_000).require_voice("Geeta").locale == "te_IN"


def test_run_command_returns_stdout_and_raises_on_failure() -> None:
    assert run_command([sys.executable, "-c", "print('ok')"]) == "ok\n"
    fail = "import sys; sys.stderr.write('boom'); sys.exit(3)"
    with pytest.raises(SayError, match=r"exit 3\): boom"):
        run_command([sys.executable, "-c", fail])
    with pytest.raises(SayUnavailableError, match="not found"):
        run_command(["/nonexistent/say", "-v", "?"])
