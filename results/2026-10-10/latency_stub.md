### Latency · `stub`

20 runs over 3 utterances, 2026-10-10. Cells are p50 / p95 ms.

| Stage | Cold p50 / p95 | Warm p50 / p95 | Budget ms | Model |
|---|---|---|---|---|
| vad | 0.02 / 0.02 (n=1) | 0.00 / 0.01 (n=19) | 300 | `stub` |
| asr | 0.01 / 0.01 (n=1) | 0.00 / 0.01 (n=19) | 250 | `stub` |
| rag | 0.00 / 0.00 (n=1) | 0.00 / 0.00 (n=19) | 30 | `stub` |
| llm | 0.01 / 0.01 (n=1) | 0.00 / 0.01 (n=19) | 600 | `stub` |
| tts | 0.02 / 0.02 (n=1) | 0.01 / 0.01 (n=19) | 300 | `stub` |
| total | 0.06 / 0.06 (n=1) | 0.02 / 0.03 (n=19) | 1480 |  |

- Cold = first call of each stage in this process (model load, warm-up).
