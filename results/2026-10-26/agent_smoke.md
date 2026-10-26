## Agent eval: collections_golden (local_mlx_sft, text mode)

- Run: 2026-10-26T08:40:32+00:00
- Caller simulator: `models/qwen2.5-7b-instruct-4bit`
- Judge: none (rule checks only)

| metric | value |
|---|---:|
| cases | 2 |
| errored cases (no scores) | 2 |
| overall pass (success ∧ action ∧ compliance) | 0.0% |
| success pass rate | - |
| action pass rate | - |
| compliance pass rate | - |
| groundedness pass rate | - |
| language pass rate | - |
| efficiency pass rate | - |
| groundedness (mean cited-claim share) | - |
| language consistency (mean) | - |
| turns per call (mean) | - |
| LARGE-route share (mean) | - |
| cost per call, INR (mean) | - |
| agent latency per turn, ms (mean) | - |

### Cases

| case | category | result | turns | final action | success | action | compliance | groundedness | language | efficiency | issues |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| happy_upi_friday | happy_path | FAIL | 0 | continue | - | - | - | - | - | - | error: RuntimeError('There is no Stream(cpu, 0) in current thread.') |
| happy_pay_today_app | happy_path | FAIL | 0 | continue | - | - | - | - | - | - | error: RuntimeError('There is no Stream(cpu, 0) in current thread.') |
