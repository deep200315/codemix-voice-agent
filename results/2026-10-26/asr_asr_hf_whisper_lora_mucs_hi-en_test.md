### ASR · `asr_hf_whisper_lora` · `openai/whisper-small`

Manifest `data/manifests/mucs_hi-en_test.jsonl`, 2026-10-26. RTF 0.11.

| Slice | Utts | Audio | WER | Scoring WER | CER | S/D/I |
|---|---|---|---|---|---|---|
| **all** | 3136 | 5.18 h | 45.3% | 42.8% | 35.2% | 9779/5268/1989 |
| code_mixed | 2507 | 4.18 h | 41.3% | 39.2% | 31.8% | 7072/3925/1516 |
| monolingual | 629 | 1.00 h | 61.6% | 57.6% | 49.8% | 2707/1343/473 |
| mucs | 3136 | 5.18 h | 45.3% | 42.8% | 35.2% | 9779/5268/1989 |

- Looping clips (more inserted words than reference words): 25 of 3136 (0.8%), contributing 0.8% of WER
- WER without looping clips: 44.4% (scoring 42.0%)
- Scoring WER maps Devanagari/Telugu/romanized spellings to one key (plan.md Task 2).
