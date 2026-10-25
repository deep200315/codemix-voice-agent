# codemix-voice-agent

Open-source voice agent for code-mixed Indian speech (Hinglish / Tenglish). The design and task list are in [plan.md](plan.md).

## Results

Every number here is reproduced by a `make` target. Off-the-shelf Whisper-small on the MUCS 2021 Hindi-English test set ([OpenSLR 104](https://www.openslr.org/104/), CC BY-SA 4.0):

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

Reproduce: `make data-mucs && make eval-asr`. Watch a run live with `make dashboard`.

### Retrieval on code-mixed queries

Recall@4 on 100 hand-written queries against the fictional lender's knowledge base (49 chunks):

| Embedder | All | Romanized Hinglish | Devanagari | Tenglish | English |
|---|---|---|---|---|---|
| Char n-gram hashing (baseline) | 73.5% | 83.7% | 43.8% | 85.7% | 78.9% |
| **BGE-M3** (multilingual) | **91.5%** | 90.7% | **93.8%** | 92.9% | 89.5% |

The multilingual embedder closes the Devanagari gap: Hindi-script questions now find the English policy text.
Reproduce: `codemix eval-rag collections --embedder hashing|bge_m3`.

### Dialogue LLM fine-tune (QLoRA)

Qwen2.5-3B-Instruct (4-bit, MLX) + a rank-16 LoRA trained on 1,937 synthetic call turns (2 epochs, Mac mini, ~4 h incl. a resume after a power cut). Scored on 379 held-out turns from templates never seen in training, with the same BGE-M3 retrieval (k=6) as at inference:

| Metric | Off-the-shelf | **Fine-tuned** |
|---|---|---|
| Valid reply schema (no repair) | 73.9% | **99.7%** |
| Reply matches the caller's language mix | 80.5% | **95.3%** |
| Pure-English reply to a code-mixed caller | 10.7% | **0.0%** |
| Policy violations | 1.8% | **0.0%** |
| Emotion accuracy | 40.6% | **62.8%** |
| Action accuracy | 62.8% | **69.4%** |
| Citation recall (gold chunk was retrieved) | 0.05 | **0.75** |
| LLM latency p50 / p95 (unfused adapter) | 1,525 / 3,113 ms | 2,211 / 2,998 ms |

Val loss 3.247 → 1.019, test loss 1.068. Caveats: the test set is synthetic (held out by template, same writers), the unfused adapter adds latency (`mlx_lm fuse` is the next step), the model never chooses `escalate_human` (escalation is enforced by rules and the router), and 1 of 379 replies looped. Full tables: `results/2026-10-25/dialogue_{base,sft}_test.md`.
Reproduce: `codemix prep-sft … && codemix train-llm && codemix eval-dialogue --config configs/local_mlx{,_sft}.yaml --rows data/synth/test.jsonl`.

## Development

```bash
make setup   # venv + dev/ASR extras (Python 3.11+)
make test
make lint    # ruff, mypy --strict, import-layer contract
```
