from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.domain.asr_eval import AsrManifestRow
from codemix.text.normalize import normalize
from codemix.training.asr_data import AsrExample, prepare_examples, subset

Clips = Callable[..., list[AsrManifestRow]]


@pytest.fixture
def tokenizer(tiny_whisper: Path) -> Any:
    from transformers import WhisperProcessor

    proc = WhisperProcessor.from_pretrained(tiny_whisper)
    proc.tokenizer.set_prefix_tokens(language="hi", task="transcribe", predict_timestamps=False)
    return proc.tokenizer


def test_labels_are_prompt_text_and_end_of_text(asr_clips: Clips, tokenizer: Any) -> None:
    row = asr_clips(1, 1)[0].model_copy(update={"text": "कल  PAY करूँगा"})
    [ex], stats = prepare_examples([row], tokenizer)
    assert list(ex.labels[:4]) == tokenizer.prefix_tokens
    assert ex.labels[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(ex.labels, skip_special_tokens=True) == normalize(row.text)
    assert ex.audio_s == 1.0
    assert stats.kept == 1 and stats.audio_hours == pytest.approx(1 / 3600)
    assert stats.tokens_per_s_p99 == len(ex.labels) - 5  # 1 s clip: 4 prompt + eot excluded


def test_filters_empty_too_long_and_too_many_tokens(asr_clips: Clips, tokenizer: Any) -> None:
    good, base = asr_clips(2, 1)
    rows = [
        good,
        base.model_copy(update={"id": "zw", "text": "​"}),  # empty once normalized
        base.model_copy(update={"id": "long", "start_s": 0.0, "end_s": 31.0}),
        base.model_copy(update={"id": "many", "text": "क" * 200}),  # 600 byte tokens
    ]
    kept, stats = prepare_examples(rows, tokenizer)
    assert [ex.row.id for ex in kept] == [good.id]
    assert (stats.rows, stats.empty_text, stats.too_long, stats.too_many_tokens) == (4, 1, 1, 1)


def test_whole_file_rows_read_their_length_from_the_header(
    asr_clips: Clips, tokenizer: Any
) -> None:
    row = asr_clips(1, 2)[0].model_copy(update={"start_s": None, "end_s": None})
    [ex], _ = prepare_examples([row], tokenizer)
    assert ex.audio_s == 2.0


def _examples(n: int, seconds: float = 2.0) -> list[AsrExample]:
    return [
        AsrExample(AsrManifestRow(id=f"r{i}", audio_path=Path("a.wav"), text="x"), (1,), seconds)
        for i in range(n)
    ]


def test_subset_caps_rows_and_hours_deterministically() -> None:
    examples = _examples(100)
    picked, dropped = subset(examples, max_rows=10, seed=1)
    assert len(picked) == 10 and dropped == 90
    assert picked == subset(examples, max_rows=10, seed=1)[0]
    assert picked != subset(examples, max_rows=10, seed=2)[0]
    by_hours, _ = subset(examples, max_hours=30 / 3600, seed=1)  # 30 s of 2 s clips
    assert len(by_hours) == 15
    assert subset(examples) == (examples, 0)
