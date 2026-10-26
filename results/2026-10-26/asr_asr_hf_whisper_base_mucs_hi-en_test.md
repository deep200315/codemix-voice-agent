### ASR · `asr_hf_whisper_base` · `openai/whisper-small`

Manifest `data/manifests/mucs_hi-en_test.jsonl`, 2026-10-26. RTF 0.16.

| Slice | Utts | Audio | WER | Scoring WER | CER | S/D/I |
|---|---|---|---|---|---|---|
| **all** | 3136 | 5.18 h | 86.3% | 80.7% | 70.9% | 17696/11848/2916 |
| code_mixed | 2507 | 4.18 h | 86.2% | 80.5% | 72.1% | 14372/9404/2306 |
| monolingual | 629 | 1.00 h | 86.9% | 81.3% | 65.4% | 3324/2444/610 |
| mucs | 3136 | 5.18 h | 86.3% | 80.7% | 70.9% | 17696/11848/2916 |

- Looping clips (more inserted words than reference words): 40 of 3136 (1.3%), contributing 1.1% of WER
- WER without looping clips: 85.2% (scoring 79.6%)
- Scoring WER maps Devanagari/Telugu/romanized spellings to one key (plan.md Task 2).
