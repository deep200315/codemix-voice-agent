from collections.abc import Callable
from itertools import islice
from pathlib import Path
from typing import Any

import pytest

from codemix.domain.asr_eval import AsrManifestRow
from codemix.training.asr_batches import epoch_batches

Clips = Callable[..., list[AsrManifestRow]]


def test_epoch_batches_are_seeded_full_and_cover_each_epoch_once() -> None:
    batches = epoch_batches(11, 3, seed=0, epoch=0)
    assert len(batches) == 3 and all(len(b) == 3 for b in batches)  # last partial batch dropped
    assert len({i for b in batches for i in b}) == 9
    assert batches == epoch_batches(11, 3, seed=0, epoch=0)
    assert batches != epoch_batches(11, 3, seed=0, epoch=1)
    assert batches != epoch_batches(11, 3, seed=1, epoch=0)


@pytest.fixture
def data(tiny_whisper: Path, asr_clips: Clips) -> tuple[Any, Any]:
    from transformers import WhisperProcessor

    from codemix.training.asr_batches import AsrCollator, AsrDataset
    from codemix.training.asr_data import prepare_examples

    proc = WhisperProcessor.from_pretrained(tiny_whisper)
    proc.tokenizer.set_prefix_tokens(language="hi", task="transcribe", predict_timestamps=False)
    examples, _ = prepare_examples(asr_clips(3, 2), proc.tokenizer)
    sot = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    return AsrDataset(examples, proc.feature_extractor), AsrCollator(sot)


def test_collator_pads_with_minus_100_and_drops_the_start_token(data: tuple[Any, Any]) -> None:
    dataset, collator = data
    items = [dataset[0], dataset[1]]
    assert items[0]["input_features"].shape == (80, 3000)
    batch = collator(items)
    assert tuple(batch["input_features"].shape) == (2, 80, 3000)
    labels = batch["labels"]
    lengths = [len(it["labels"]) - 1 for it in items]
    assert labels.shape[1] == max(lengths)
    for row, item, n in zip(labels.tolist(), items, lengths, strict=True):
        assert row[:n] == item["labels"][1:]  # <|startoftranscript|> removed
        assert row[n:] == [-100] * (labels.shape[1] - n)


def test_micro_batches_resume_mid_epoch_where_they_left_off(data: tuple[Any, Any]) -> None:
    from codemix.training.asr_batches import micro_batches

    dataset, collator = data

    def run(start: int, n: int) -> list[list[list[int]]]:
        it = micro_batches(dataset, collator, batch_size=2, seed=5, start=start, num_workers=0)
        return [b["labels"].tolist() for b in islice(it, n)]

    full = run(0, 7)  # 3 batches per epoch: crosses two epoch boundaries
    assert run(4, 3) == full[4:]
    assert full[:3] != full[3:6]  # each epoch is reshuffled


def test_dataset_and_collator_survive_pickling_for_spawned_workers(data: tuple[Any, Any]) -> None:
    import pickle

    from codemix.training.asr_batches import ignore_sigint

    dataset, collator = data
    copy, collate = pickle.loads(pickle.dumps((dataset, collator)))
    assert copy[1]["labels"] == dataset[1]["labels"]
    assert (copy[1]["input_features"] == dataset[1]["input_features"]).all()
    assert collate([copy[0]])["labels"].tolist() == collator([dataset[0]])["labels"].tolist()
    assert pickle.loads(pickle.dumps(ignore_sigint)) is ignore_sigint
