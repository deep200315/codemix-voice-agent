### Latency · `local_mlx_fused`

50 runs over 10 utterances, 2026-10-25. Cells are p50 / p95 ms.

| Stage | Cold p50 / p95 | Warm p50 / p95 | Budget ms | Model |
|---|---|---|---|---|
| vad | 0.01 / 0.01 (n=1) | 0.00 / 0.01 (n=49) | 300 | `stub` |
| lid | 0.41 / 0.41 (n=1) | 0.29 / 0.50 (n=49) | 5 |  |
| asr | 1729.70 / 1729.70 (n=1) | 519.86 / 6135.36 (n=49) | 250 | `mlx_whisper:mlx-community/whisper-small-mlx` |
| rag | 2351.82 / 2351.82 (n=1) | 82.07 / 92.24 (n=49) | 30 | `faiss:BAAI/bge-m3` |
| llm | 2602.25 / 2602.25 (n=1) | 1950.23 / 3225.84 (n=49) | 600 | `mlx:models/llm_fused/qwen2.5-3b-collections-4bit` |
| tts | 0.03 / 0.03 (n=1) | 0.01 / 0.02 (n=49) | 300 | `stub` |
| total | 6684.23 / 6684.23 (n=1) | 3648.90 / 8547.95 (n=49) | 1480 |  |

- Cold = first call of each stage in this process (model load, warm-up).
