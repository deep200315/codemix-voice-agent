from pathlib import Path


def test_merged_checkpoint_loads_and_matches_the_adapter(
    tiny_whisper: Path, tmp_path: Path
) -> None:
    import peft
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from codemix.training.asr_merge import adapter_base_model, merge_and_save

    torch.manual_seed(0)
    base = WhisperForConditionalGeneration.from_pretrained(tiny_whisper)
    lora = peft.LoraConfig(r=2, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    tuned = peft.get_peft_model(base, lora).eval()
    tuned.save_pretrained(tmp_path / "adapter")
    assert adapter_base_model(tmp_path / "adapter") == str(tiny_whisper)

    out = merge_and_save(tmp_path / "adapter", tmp_path / "merged")
    merged = WhisperForConditionalGeneration.from_pretrained(out).eval()
    assert not any("lora" in name for name in merged.state_dict())
    WhisperProcessor.from_pretrained(out)  # a complete checkpoint, processor included
    features = torch.randn(1, 80, 3000)
    labels = torch.tensor([[300, 301, 302]])
    with torch.no_grad():
        want = tuned(input_features=features, labels=labels).logits
        got = merged(input_features=features, labels=labels).logits
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    assert (
        merged.generation_config.lang_to_id["<|hi|>"] == base.generation_config.lang_to_id["<|hi|>"]
    )
