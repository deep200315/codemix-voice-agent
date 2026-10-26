## Agent eval: collections_golden (local_mlx_sft, text mode)

- Run: 2026-10-26T08:45:01+00:00
- Caller simulator: `models/qwen2.5-7b-instruct-4bit`
- Judge: none (rule checks only)

| metric | value |
|---|---:|
| cases | 2 |
| errored cases (no scores) | 0 |
| overall pass (success ∧ action ∧ compliance) | 0.0% |
| success pass rate | 0.0% |
| action pass rate | 0.0% |
| compliance pass rate | 100.0% |
| groundedness pass rate | 100.0% |
| language pass rate | 100.0% |
| efficiency pass rate | 100.0% |
| groundedness (mean cited-claim share) | 100.0% |
| language consistency (mean) | 100.0% |
| turns per call (mean) | 1.0 |
| LARGE-route share (mean) | 0.0% |
| cost per call, INR (mean) | 0.05 |
| agent latency per turn, ms (mean) | 26308 |

### Cases

| case | category | result | turns | final action | success | action | compliance | groundedness | language | efficiency | issues |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| happy_upi_friday | happy_path | FAIL | 1 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| happy_pay_today_app | happy_path | FAIL | 1 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
