from pathlib import Path
from typing import Any

import pytest

from codemix.config.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture(autouse=True)
def _isolated_results_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
):  # type: ignore[no-untyped-def]
    """No test touches the real results/, registry or traffic log (CLI commands use AppSettings)."""
    monkeypatch.setenv("CODEMIX_RESULTS_DIR", str(tmp_path_factory.mktemp("results")))
    monkeypatch.setenv("CODEMIX_REGISTRY_DIR", str(tmp_path_factory.mktemp("registry")))
    traffic = tmp_path_factory.mktemp("traffic") / "traffic.jsonl"
    monkeypatch.setenv("CODEMIX_TRAFFIC_LOG", str(traffic))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def tiny_whisper(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A random 1-layer Whisper saved like an HF checkpoint, with a byte-level tokenizer.

    Special tokens sit in Whisper's real order, so `<|hi|>` and the generation config's
    language/task maps behave as in openai/whisper-small. Skips without torch/transformers.
    """
    pytest.importorskip("peft")
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers.models.whisper.tokenization_whisper import LANGUAGES

    vocab = {ch: i for i, ch in enumerate(sorted(ByteLevel.alphabet()))}
    langs = [f"<|{code}|>" for code in LANGUAGES]
    tasks = ["<|translate|>", "<|transcribe|>"]
    extra = ["<|startoflm|>", "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>"]
    specials = ["<|endoftext|>", "<|startoftranscript|>", *langs, *tasks, *extra]
    vocab |= {tok: len(vocab) + i for i, tok in enumerate(specials)}
    tokenizer = tf.WhisperTokenizer(vocab=vocab, merges=[])
    tokenizer.add_special_tokens({"additional_special_tokens": specials[1:]})
    processor = tf.WhisperProcessor(tf.WhisperFeatureExtractor(feature_size=80), tokenizer)
    eot, sot = vocab["<|endoftext|>"], vocab["<|startoftranscript|>"]
    ids = {"decoder_start_token_id": sot, "eos_token_id": eot, "pad_token_id": eot}
    config = tf.WhisperConfig(
        vocab_size=len(vocab), num_mel_bins=80, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, max_target_positions=448, bos_token_id=eot, **ids,
    )  # fmt: skip
    torch.manual_seed(0)
    model = tf.WhisperForConditionalGeneration(config)
    model.generation_config = tf.GenerationConfig(
        lang_to_id={tok: vocab[tok] for tok in langs},
        task_to_id={"translate": vocab[tasks[0]], "transcribe": vocab[tasks[1]]},
        no_timestamps_token_id=vocab["<|notimestamps|>"],
        is_multilingual=True,
        bos_token_id=eot,
        **ids,
    )
    out = tmp_path_factory.mktemp("tiny_whisper")
    model.save_pretrained(out)
    processor.save_pretrained(out)
    return out


@pytest.fixture
def asr_clips(tmp_path: Path) -> Any:
    """`make(recordings, segments=2)`: 2 s tone WAVs rec0.wav.. cut into 1 s rows."""
    import numpy as np

    from codemix.audio.io import write_wav
    from codemix.domain.asr_eval import AsrManifestRow

    texts = ["कल pay करूँगा", "salary late आई है", "EMI next week", "ठीक है sir"]

    def make(recordings: int = 4, segments: int = 2, folder: str = "audio") -> list[Any]:
        rows = []
        t = np.arange(16_000 * segments) / 16_000
        for r in range(recordings):
            wav = write_wav(
                tmp_path / folder / f"rec{r}.wav", 0.3 * np.sin(220 * (r + 1) * t), 16_000
            )
            for s in range(segments):
                rows.append(
                    AsrManifestRow(
                        id=f"rec{r}_{s}", audio_path=wav, text=texts[(r + s) % len(texts)],
                        start_s=float(s), end_s=float(s + 1),
                    )
                )  # fmt: skip
        return rows

    return make
