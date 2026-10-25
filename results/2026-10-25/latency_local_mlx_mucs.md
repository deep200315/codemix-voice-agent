### Latency · `local_mlx`

50 runs over 10 utterances, 2026-10-25. Cells are p50 / p95 ms.

| Stage | Cold p50 / p95 | Warm p50 / p95 | Budget ms | Model |
|---|---|---|---|---|
| vad | 0.01 / 0.01 (n=1) | 0.00 / 0.01 (n=49) | 300 | `stub` |
| asr | 1701.39 / 1701.39 (n=1) | 508.95 / 5235.02 (n=49) | 250 | `mlx_whisper:mlx-community/whisper-small-mlx` |
| rag | 2106.07 / 2106.07 (n=1) | 61.88 / 95.03 (n=49) | 30 | `faiss:BAAI/bge-m3` |
| llm | 3348.81 / 3348.81 (n=1) | 1563.27 / 3052.89 (n=49) | 600 | `mlx:mlx-community/Qwen2.5-3B-Instruct-4bit` |
| tts | 0.05 / 0.05 (n=1) | 0.01 / 0.01 (n=49) | 300 | `stub` |
| total | 7156.32 / 7156.32 (n=1) | 2813.90 / 6887.59 (n=49) | 1480 |  |

- Cold = first call of each stage in this process (model load, warm-up).
