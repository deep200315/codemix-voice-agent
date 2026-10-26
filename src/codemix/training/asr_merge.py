"""Merge a Whisper LoRA adapter into its base model as a full HF checkpoint (Task 10).

The merged folder (weights, generation config, processor) loads with
`WhisperForConditionalGeneration.from_pretrained`, so the `hf_whisper` backend can use it as
`model`, and it is the input for an MLX or CTranslate2 conversion.
"""

import importlib
import json
from pathlib import Path
from typing import Any


def adapter_base_model(adapter_dir: Path) -> str:
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    return str(config["base_model_name_or_path"])


def merge_and_save(
    adapter_dir: str | Path, out_dir: str | Path, *, base_model: str | None = None
) -> Path:
    """`base_model` defaults to the one recorded in the adapter's adapter_config.json."""
    transformers: Any = importlib.import_module("transformers")
    peft: Any = importlib.import_module("peft")
    adapter_dir, out_dir = Path(adapter_dir), Path(out_dir)
    base = base_model or adapter_base_model(adapter_dir)
    model = transformers.WhisperForConditionalGeneration.from_pretrained(base)
    merged = peft.PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(out_dir))
    transformers.WhisperProcessor.from_pretrained(base).save_pretrained(str(out_dir))
    return out_dir
