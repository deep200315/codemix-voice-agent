"""Batches for the Whisper LoRA loop: features on the fly, a resumable order (Task 10).

Each epoch is a seeded shuffle split into full batches, so micro-batch `k` of a run is a
pure function of (seed, k): a resumed run continues mid-epoch exactly where it stopped.
The dataset and collator are plain picklable classes, so DataLoader workers (spawned on
macOS) compute log-mels in parallel with the GPU.
"""

import importlib
import random
import signal
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from codemix.audio.io import TARGET_SR, load_audio
from codemix.training.asr_data import AsrExample

AudioLoader = Callable[[Path, float | None, float | None], np.ndarray]
IGNORE_INDEX = -100


class AsrDataset:
    def __init__(
        self,
        examples: Sequence[AsrExample],
        feature_extractor: Any,
        loader: AudioLoader = load_audio,
    ) -> None:
        self.examples = list(examples)
        self.feature_extractor = feature_extractor
        self.loader = loader

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict[str, Any]:
        ex = self.examples[i]
        audio = self.loader(ex.row.audio_path, ex.row.start_s, ex.row.end_s)
        mel = self.feature_extractor(audio, sampling_rate=TARGET_SR, return_tensors="np")
        return {"input_features": mel.input_features[0], "labels": list(ex.labels)}


class AsrCollator:
    """Stacks features; drops the decoder start token and pads labels with -100.

    Whisper prepends `decoder_start_token_id` itself when it shifts the labels right.
    """

    def __init__(self, decoder_start_token_id: int) -> None:
        self.start = decoder_start_token_id

    def __call__(self, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        torch: Any = importlib.import_module("torch")
        labels = [
            it["labels"][1:] if it["labels"][:1] == [self.start] else it["labels"] for it in items
        ]
        padded = torch.full((len(labels), max(map(len, labels))), IGNORE_INDEX, dtype=torch.long)
        for row, ids in enumerate(labels):
            padded[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        features = np.stack([it["input_features"] for it in items]).astype(np.float32)
        return {"input_features": torch.from_numpy(features), "labels": padded}


def ignore_sigint(worker_id: int) -> None:
    """DataLoader workers leave Ctrl-C to the main process, which checkpoints and stops."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def epoch_batches(n: int, batch_size: int, *, seed: int, epoch: int) -> list[list[int]]:
    order = list(range(n))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return [order[i : i + batch_size] for i in range(0, n - batch_size + 1, batch_size)]


def micro_batches(
    dataset: AsrDataset,
    collator: AsrCollator,
    *,
    batch_size: int,
    seed: int,
    start: int = 0,
    num_workers: int = 0,
) -> Iterator[dict[str, Any]]:
    """Endless collated micro-batches, epoch after epoch, from micro-batch number `start`."""
    torch: Any = importlib.import_module("torch")
    per_epoch = len(dataset) // batch_size
    if per_epoch < 1:
        raise ValueError(f"{len(dataset)} training examples < batch_size {batch_size}")
    epoch, offset = divmod(start, per_epoch)
    while True:
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_sampler=epoch_batches(len(dataset), batch_size, seed=seed, epoch=epoch)[offset:],
            collate_fn=collator,
            num_workers=num_workers,
            worker_init_fn=ignore_sigint if num_workers else None,
            generator=torch.Generator().manual_seed(seed + epoch),  # keeps the global RNG intact
        )
        yield from loader
        epoch, offset = epoch + 1, 0
