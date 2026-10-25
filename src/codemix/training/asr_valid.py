"""Validation during an ASR LoRA run: teacher-forced loss and WER on a fixed subset (Task 10).

The WER function is passed in (the CLI passes `evals.metrics.wer.wer`): evals and training are
independent layers in the import-linter contract, so training cannot import it. Decoding is
HfWhisperASR's greedy, length-budgeted decoding without the loop guard: it scores the model.
"""

import importlib
import time
from collections.abc import Callable, Sequence
from typing import Any

from codemix.components.asr.hf_whisper import decode_features
from codemix.config.stages import HfWhisperASRConfig
from codemix.domain.asr_training import AsrValidPoint
from codemix.text.normalize import normalize
from codemix.training.asr_batches import IGNORE_INDEX, AsrCollator, AsrDataset
from codemix.training.asr_config import AsrTrainConfig

WerFn = Callable[[Sequence[str], Sequence[str]], float]


def validate(
    model: Any,
    processor: Any,
    dataset: AsrDataset,
    collator: AsrCollator,
    *,
    step: int,
    cfg: AsrTrainConfig,
    device: str,
    wer_fn: WerFn | None,
) -> AsrValidPoint:
    torch: Any = importlib.import_module("torch")
    t0 = time.perf_counter()
    decoding = HfWhisperASRConfig(model=cfg.base_model, language=cfg.language)
    loss_sum, tokens = 0.0, 0
    refs: list[str] = []
    hyps: list[str] = []
    model.eval()
    for start in range(0, len(dataset), cfg.valid_batch_size):
        idx = range(start, min(start + cfg.valid_batch_size, len(dataset)))
        examples = [dataset.examples[i] for i in idx]
        batch = collator([dataset[i] for i in idx])
        features, labels = batch["input_features"].to(device), batch["labels"].to(device)
        with torch.inference_mode():
            loss = model(input_features=features, labels=labels, use_cache=False).loss
        n = int((labels != IGNORE_INDEX).sum())
        loss_sum, tokens = loss_sum + float(loss) * n, tokens + n
        longest = max(ex.audio_s for ex in examples)
        decoded = decode_features(model, processor.tokenizer, features, decoding, audio_s=longest)
        refs += [normalize(ex.row.text) for ex in examples]
        hyps += [normalize(d.text) for d in decoded]
    model.train()

    def score(for_scoring: bool) -> float | None:
        if wer_fn is None:
            return None
        return wer_fn(
            [normalize(r, for_scoring=for_scoring) for r in refs],
            [normalize(h, for_scoring=for_scoring) for h in hyps],
        )

    return AsrValidPoint(
        step=step,
        loss=loss_sum / max(tokens, 1),
        wer=score(False),
        wer_scoring=score(True),
        n_utterances=len(dataset),
        seconds=time.perf_counter() - t0,
    )
