# Ops stack

Tracing, metrics, experiment tracking and annotation for the voice agent (plan.md §8).

```bash
docker compose --profile ops up -d                  # Langfuse, Prometheus, Grafana, MLflow, Argilla
docker compose --profile agent --profile ops up -d  # ...plus the agent server (needs Task 12's Dockerfile + `codemix serve`)
docker compose --profile ops down                   # add -v to wipe the volumes
```

| Service | URL | Login (local defaults, override in `.env`) |
|---|---|---|
| Langfuse (traces) | http://localhost:3000 | `admin@codemix.local` / `codemix-admin` |
| Grafana (dashboard "Codemix voice agent") | http://localhost:3001 | anonymous viewer; `admin` / `admin` |
| Prometheus (alerts at `/alerts`) | http://localhost:9090 | none |
| MLflow | http://localhost:5001 | none (5000 is AirPlay on macOS) |
| Argilla | http://localhost:6900 | `argilla` / `codemix-argilla` |
| MinIO console (Langfuse blobs) | http://localhost:9003 | `minio` / `codemix-minio` |

All ports bind to 127.0.0.1. On a cloud VM, reach them through an SSH tunnel.

## Metrics

Prometheus scrapes `:9464/metrics` on the compose `agent` service and on the host. To fill the
dashboard without the server, run synthetic stub-pipeline turns on the host:

```bash
codemix metrics-serve --simulate            # --host 0.0.0.0 on Linux so the container can reach it
```

Alert rules are in `prometheus/alerts.yml`: p95 stage latency over its §2.4 budget (exported as
`stage_latency_budget_ms`), schema failures over 2%, guard-trigger spikes, and LARGE-route share
over `max_large_ratio` (0.3).

## Traces

Each pipeline turn becomes one trace: a `call_turn` root span with one child span per stage.
Audio is attached only as a reference (`audio.ref`), and transcripts are PII-redacted. Where
spans go depends on `CODEMIX_OTEL_ENDPOINT`:

- **Unset** (default): one JSON line per span in `CODEMIX_TRACE_JSONL` (`results/traces.jsonl`).
- **Set**: spans go over OTLP/HTTP. Any batch the collector rejects or can't receive (for example
  when the stack is down) is written to the same JSONL file, and a warning is logged once. If
  `opentelemetry-exporter-otlp` isn't installed, tracing goes to JSONL only.

To send traces to the local Langfuse (needs the `[ops]` extra):

```bash
export CODEMIX_OTEL_ENDPOINT=http://localhost:3000/api/public/otel/v1/traces
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic $(printf pk-lf-codemix-local:sk-lf-codemix-local | base64)"
jq -c 'select(.name == "call_turn") | .attributes' results/traces.jsonl   # inspect the fallback file
```

## Span attributes the metrics read

| Span | Attribute | Metric |
|---|---|---|
| `route` | `route` (`small` / `large` / `human` / `clarify`) | `route_total{route}`; inferred when there is no route span |
| `llm` | `schema_valid: false` | `schema_fail_total` |
| `guard` | `violations` (count) > 0 | `guard_trigger_total` |
| `lid` | `lang` | `language_mix_total{lang}`; falls back to the transcript's `lang_tags` |
| any | `cost_inr` | `call_cost_inr_total` |
| `rag` | `chunk_ids` (comma-joined) | not a metric; exported on the span |
