### ASR · `asr_mlx_loop_guard` · `mlx-community/whisper-small-mlx`

Manifest `data/manifests/mucs_hi-en_test.jsonl`, 2026-10-26. RTF 0.46.

| Slice | Utts | Audio | WER | Scoring WER | CER | S/D/I |
|---|---|---|---|---|---|---|
| **all** | 3136 | 5.18 h | 85.1% | 78.7% | 75.4% | 18942/9510/3573 |
| code_mixed | 2507 | 4.18 h | 85.2% | 78.7% | 76.3% | 15460/7461/2872 |
| monolingual | 629 | 1.00 h | 84.9% | 78.6% | 71.6% | 3482/2049/701 |
| mucs | 3136 | 5.18 h | 85.1% | 78.7% | 75.4% | 18942/9510/3573 |

- Looping clips (more inserted words than reference words): 66 of 3136 (2.1%), contributing 1.9% of WER
- WER without looping clips: 83.2% (scoring 76.8%)
- Scoring WER maps Devanagari/Telugu/romanized spellings to one key (plan.md Task 2).
