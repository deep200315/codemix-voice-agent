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
| Indic Parler, style per emotion, Telugu speaker **Kiran** | 29.9% / 54.2% | 34.8% / 62.5% | 11.7% / 27.9% |
| Indic Parler, style per emotion, Telugu speaker **Prakash** | 41.3% / 65.9% | 49.4% / 77.8% | 11.7% / 27.9% |

- Parler and the macOS voices are equally intelligible on Telugu; the emotion styles cost about
  one CER point. Kiran matches Lalitha; Prakash, the most natural voice in the six-line study
  (`tts_candidates_te.md`), is markedly less intelligible to Whisper over 40 Telugu lines (see the
  per-line note below).
- Per line, Prakash's gap is the pure-English lines: on the four English sentences read by the
  Telugu voice he produces babble or loops (CER 0.59-2.0; Kiran and Lalitha 0.00-0.06), while on
  the 36 Telugu lines he is close to the others (median CER 0.23 vs 0.20 Kiran, 0.18 Lalitha).
  Kiran keeps Lalitha's intelligibility with the higher naturalness score, so it is the safe
  default; Prakash would need English-only sentences routed to another voice. Per-line data:
  `data/tts_samples/speaker_lines.json` (gitignored). Naturalness, which this cannot measure, is what the MOS study rates.
- Mean clip length, Parler improved vs baseline: empathetic 5.0 s vs 4.1 s, cheerful 3.5 s vs 3.9 s, firm 4.3 s vs 4.5 s, apologetic 4.9 s vs 4.1 s.

Reproduce: `.venv-tts/bin/codemix render-tts --config configs/{improved,baseline}.yaml`,
`codemix render-tts --config configs/local_mlx_say.yaml`, then the round-trip script
(Whisper turbo, `codemix.evals.metrics.wer.cer`).

### Deterministic re-score, and the shipped voice (Kiran + styles + loanword lexicon)

The table above used Whisper's default temperature fallback, which resamples hard clips and
made two runs of the same set differ by 14 CER points. This re-score decodes greedily
(temperature 0, no fallback), so it is reproducible; absolute numbers are higher, the ordering
is what matters. "Spelled" = the reference with English loanwords written in Telugu /
Devanagari script, as `text/loanwords.py` gives the voice; "best of two" scores each line
against whichever spelling Whisper chose. NISQA-TTS (naturalness predictor, 1-5) on the same
clips, from the 2026-10-30 study's harness.

| Voice (Telugu-voice lines, n=40) | CER vs Latin | CER vs spelled | best of two | NISQA-TTS |
|---|---:|---:|---:|---:|
| Parler, Lalitha, styles (`improved`) | 47.6% | 43.1% | 39.9% | 3.62 |
| Parler, Kiran, styles | 35.6% | 34.3% | 30.7% | 4.38 |
| **Parler, Kiran, styles, loanword lexicon (shipped)** | 35.0% | 31.2% | **27.9%** | 4.31 |
| macOS Geeta, prosody per emotion | 59.3% | 55.0% | 51.8% | - |

Hindi-voice lines (n=10): Kiran 11.7% / 10.6% / 7.4% (NISQA 4.43); with the lexicon 13.2% /
10.6% / 7.5% (NISQA 4.52); Lalitha-table default Divya is the Hindi voice in both.

- Kiran over Lalitha: -9 CER points and +0.76 NISQA on the full set, confirming the six-line
  study.
- The lexicon on the shipped voice: -2.8 CER points (best of two), naturalness unchanged
  (-0.07 Telugu, +0.09 Hindi, both within noise). The +0.5 MOS in the study was for Lalitha;
  Kiran already read Latin loanwords well. It stays on for the intelligibility gain.
- Greedy decoding exposes the macOS Telugu voice: 59% CER, where fallback decoding had hidden
  the gap to Parler.

Files: `data/tts_samples/{improved,improved_kiran,improved_kiran_lex,local_mlx_say}/`
(gitignored), `roundtrip_greedy.json`, `nisqa.jsonl` per set.
