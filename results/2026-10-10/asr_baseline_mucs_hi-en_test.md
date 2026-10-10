### ASR · `baseline` · `mlx-community/whisper-small-mlx`

Manifest `data/manifests/mucs_hi-en_test.jsonl`, 2026-10-10. RTF 0.26.

| Slice | Utts | Audio | WER | Scoring WER | CER | S/D/I |
|---|---|---|---|---|---|---|
| **all** | 3136 | 5.18 h | 136.2% | 129.3% | 111.7% | 23022/5363/22838 |
| code_mixed | 2507 | 4.18 h | 132.9% | 125.9% | 110.8% | 18593/4310/17332 |
| monolingual | 629 | 1.00 h | 149.7% | 143.2% | 115.3% | 4429/1053/5506 |
| mucs | 3136 | 5.18 h | 136.2% | 129.3% | 111.7% | 23022/5363/22838 |

- Looping clips (more inserted words than reference words): 508 of 3136 (16.2%), contributing 52.0% of WER
- WER without looping clips: 83.0% (scoring 75.6%)
- Scoring WER maps Devanagari/Telugu/romanized spellings to one key (plan.md Task 2).
