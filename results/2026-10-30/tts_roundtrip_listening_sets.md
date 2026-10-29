### TTS intelligibility: the listening-test clip sets, round-tripped through Whisper large-v3-turbo

50 lines per system (`scenarios/collections/eval/tts_lines.yaml`: 30 Tenglish, 10 English in the
Telugu voice, 10 Hinglish), loudness-matched, transcribed by Whisper large-v3-turbo (forced
language), loop guard applied, scored with the scoring normalizer (scripts mapped to one key). The
absolute numbers are inflated by Whisper's own Telugu errors and by English loanwords it writes in
Telugu script; the comparison across systems is what matters. 2026-10-30.

| System | All (CER / WER) | Telugu-voice lines (n=40) | Hindi lines (n=10) |
|---|---:|---:|---:|
| macOS voices (Geeta / Lekha, prosody per emotion) | 30.7% / 58.8% | 36.6% / 70.9% | 9.2% / 20.2% |
| Indic Parler, one fixed description (`baseline`) | **27.3% / 55.4%** | **31.9% / 65.5%** | 10.4% / 23.1% |
| Indic Parler, style per emotion (`improved`) | 28.5% / 57.2% | 33.1% / 66.4% | 11.7% / 27.9% |

- Parler and the macOS voices are equally intelligible on Telugu; the emotion styles cost about
  one CER point. Naturalness, which this cannot measure, is what the MOS study rates.
- Mean clip length, Parler improved vs baseline: empathetic 5.0 s vs 4.1 s, cheerful 3.5 s vs 3.9 s, firm 4.3 s vs 4.5 s, apologetic 4.9 s vs 4.1 s.

Reproduce: `.venv-tts/bin/codemix render-tts --config configs/{improved,baseline}.yaml`,
`codemix render-tts --config configs/local_mlx_say.yaml`, then the round-trip script
(Whisper turbo, `codemix.evals.metrics.wer.cer`).
