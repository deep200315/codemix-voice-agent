from pathlib import Path
from typing import Any

import numpy as np
import pytest

from codemix.config.stages import HfWhisperASRConfig
from codemix.domain.enums import Lang


def _cfg(model: Path, **kw: Any) -> HfWhisperASRConfig:
    return HfWhisperASRConfig(model=str(model), device="cpu", **kw)


def test_token_budget_grows_with_audio_and_is_capped() -> None:
    from codemix.components.asr.hf_whisper import new_token_budget

    cfg = HfWhisperASRConfig()
    assert new_token_budget(cfg, 1.0) == 12 + 16
    assert new_token_budget(cfg, 10.0) == 120 + 16
    assert new_token_budget(cfg, 60.0) == 444  # 448 decoder positions - the 4-token prompt
    assert new_token_budget(HfWhisperASRConfig(tokens_per_s=8.0), 2.5) == 20 + 16


def test_transcribes_with_a_budget_and_forced_language(tiny_whisper: Path) -> None:
    from codemix.components.asr.hf_whisper import HfWhisperASR

    asr = HfWhisperASR(_cfg(tiny_whisper, num_beams=2, no_repeat_ngram_size=12))
    calls: list[dict[str, Any]] = []
    generate = asr.model.generate

    def spy(**kw: Any) -> Any:
        calls.append(kw)
        return generate(**kw)

    asr.model.generate = spy
    audio = np.random.default_rng(0).standard_normal(8_000).astype(np.float32) * 0.1
    t = asr.transcribe(audio, 16_000)
    assert t.audio_ms == 500
    assert t.lang_tags == (Lang.HI_EN,)
    assert 0.0 <= t.confidence <= 1.0
    kw = calls[0]
    assert (kw["language"], kw["task"], kw["num_beams"]) == ("hi", "transcribe", 2)
    assert kw["max_new_tokens"] == 6 + 16 and kw["no_repeat_ngram_size"] == 12
    assert "repetition_penalty" not in kw  # 1.0 = off


def test_mean_logprob_covers_text_tokens_only() -> None:
    torch = pytest.importorskip("torch")
    from codemix.components.asr.hf_whisper import mean_text_logprobs

    eos = 3  # ids >= <|endoftext|> are special: the prompt, end of text, padding
    probs = torch.tensor([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.03125]).log()
    logits = probs.expand(2, 4, 6)  # (batch, positions, vocab)
    targets = torch.tensor([[4, 0, 1, eos], [4, eos, eos, eos]])
    first, second = mean_text_logprobs(torch, logits, targets, eos)
    assert first == pytest.approx((np.log(0.5) + np.log(0.25)) / 2)
    assert second is None  # nothing before end-of-text


@pytest.mark.parametrize("with_prompt", [False, True])  # transformers 5 drops the prompt
def test_confidence_is_the_mean_probability_of_the_decoded_text(
    tiny_whisper: Path, with_prompt: bool
) -> None:
    import torch

    from codemix.components.asr.hf_whisper import HfWhisperASR, decoder_prompt

    asr = HfWhisperASR(_cfg(tiny_whisper))
    tok = asr.processor.tokenizer
    text = tok("कल pay", add_special_tokens=False).input_ids
    prompt = decoder_prompt(asr.model.generation_config, asr.cfg)
    ids = [*prompt, *text, tok.eos_token_id]
    asr.model.generate = lambda **kw: torch.tensor([ids if with_prompt else ids[len(prompt) :]])
    audio = np.random.default_rng(1).standard_normal(16_000).astype(np.float32) * 0.1
    t = asr.transcribe(audio, 16_000)
    assert t.text == "कल pay"

    mel = asr.processor.feature_extractor(audio, sampling_rate=16_000, return_tensors="pt")
    full = torch.tensor([ids])
    with torch.no_grad():
        logits = asr.model(input_features=mel.input_features, decoder_input_ids=full[:, :-1]).logits
    logp = logits.log_softmax(-1).gather(-1, full[:, 1:, None])[0, :, 0]
    want = logp[len(prompt) - 1 : len(prompt) - 1 + len(text)].mean().exp()
    assert t.confidence == pytest.approx(float(want), rel=1e-5)


def test_rejects_other_sample_rates(tiny_whisper: Path) -> None:
    from codemix.components.asr.hf_whisper import HfWhisperASR

    with pytest.raises(ValueError, match="16 kHz"):
        HfWhisperASR(_cfg(tiny_whisper)).transcribe(np.zeros(800, dtype=np.float32), 8_000)


def test_lora_adapter_is_merged_at_load(tiny_whisper: Path, tmp_path: Path) -> None:
    import peft
    import torch
    from transformers import WhisperForConditionalGeneration

    from codemix.components.asr.hf_whisper import HfWhisperASR

    base = WhisperForConditionalGeneration.from_pretrained(tiny_whisper)
    lora = peft.LoraConfig(r=2, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    peft.get_peft_model(base, lora).save_pretrained(tmp_path / "adapter")
    plain = HfWhisperASR(_cfg(tiny_whisper)).model
    tuned = HfWhisperASR(_cfg(tiny_whisper, adapter=str(tmp_path / "adapter"))).model
    assert type(tuned) is type(plain)  # merged back into a plain Whisper
    q = "model.encoder.layers.0.self_attn.q_proj.weight"
    assert not torch.equal(plain.state_dict()[q], tuned.state_dict()[q])


def test_loop_guard_is_applied(monkeypatch: pytest.MonkeyPatch, tiny_whisper: Path) -> None:
    from codemix.components.asr import hf_whisper

    looped = [hf_whisper.Decoded(text="ठीक है " + "अगर " * 50, mean_logprob=-0.5)]
    monkeypatch.setattr(hf_whisper, "decode_features", lambda *a, **k: looped)
    audio = np.zeros(16_000, dtype=np.float32)
    guarded = hf_whisper.HfWhisperASR(_cfg(tiny_whisper, loop_guard=True))
    assert guarded.transcribe(audio, 16_000).text == "ठीक है अगर"
    plain = hf_whisper.HfWhisperASR(_cfg(tiny_whisper))
    assert len(plain.transcribe(audio, 16_000).text.split()) == 52


def test_factory_builds_it(tiny_whisper: Path) -> None:
    from codemix.components.asr.hf_whisper import HfWhisperASR
    from codemix.components.factory import build_asr

    assert isinstance(build_asr(_cfg(tiny_whisper)), HfWhisperASR)
