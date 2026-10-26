# Drift + feedback loop (plan.md §8.5)

```
server ──TrafficLog──▶ data/traffic/traffic.jsonl ──make drift (weekly)──▶ results/<date>/drift.{json,md}
                                   │                                          (exit 2 on alert)
                                   └─ select_for_review ──▶ review queue ──▶ annotators
                                                                                │
   next fine-tune round ◀── export_relabelled (new manifest_hash) ◀─────────────┘
```

1. **Log.** `codemix serve` puts a `TrafficObserver` on every pipeline, which appends
   `record_from_result(result, session_id, config_name)` to `--traffic-log` (default
   `CODEMIX_TRAFFIC_LOG`, `data/traffic/traffic.jsonl`) after every turn. Audio is stored
   elsewhere and referenced by path. `codemix eval-latency --traffic-log` logs replayed
   recordings the same way, which is how a pre-launch window is built from test audio.
2. **Reference.** `codemix build-reference <rows.jsonl ...>` bins every feature (ASR confidence,
   Indic share, utterance length, warm latency, language, route, intent) at the reference's
   quantiles and keeps an embedding sample. Build it from the eval set (synthetic test split,
   ASR eval log). Once the agent is live, rebuild it from a signed-off week of traffic, so the
   gap between eval text and live ASR output isn't reported as drift every week.
3. **Weekly check.** `make drift` computes PSI per feature (warn > 0.1, alert > 0.2) and
   an MMD permutation test on embeddings (alert at p < 0.01, pass `--embedder` to enable it).
   Windows under 200 values per feature are skipped, because PSI on small samples is noise.
   `alert_reason(detector.check(window))` can feed `CanaryRouter(alert_source=...)`.
4. **Queue.** `select_for_review` picks low-confidence turns, guard triggers, handoffs and failed
   agent-eval cases (`suites=`), each with its call history. `make drift` appends them to
   `data/review/queue.jsonl`, skipping ids already queued. To review in Argilla, push the same
   items to `ArgillaReviewQueue` (needs the `[ops]` extra). `push_for_review(turns, "drift")`
   queues the turns behind a drift alert.
5. **Relabel.** Annotators fill `corrected_text` (transcript) and/or `corrected_reply`. In the
   JSONL queue use `JsonlReviewQueue.label`; in Argilla, use the two text questions.
6. **Export + retrain.** `export_relabelled(queue.labelled(), out_dir, parent=<current hash>)`
   writes `relabelled.jsonl` (reply fixes with history, for LLM SFT), `asr_manifest.jsonl`
   (transcript fixes with audio, for the ASR LoRA) and `manifest.json`. `manifest_hash` covers
   the file hashes and the parent hash, so every relabel gets a new hash. Log it with the
   training run (MLflow) so each adapter traces back to its data.
7. **Ship safely.** The retrained candidate goes through shadow replay (`codemix shadow`) on
   logged traffic first, then a canary (`canary_ratio`) that rolls back automatically when
   an alert fires.
