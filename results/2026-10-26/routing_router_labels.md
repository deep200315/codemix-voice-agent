## Routing: quality vs cost (holdout 30% of calls, 116 turns)

Labels `data/router/router_labels.jsonl`; LARGE label when it wins by > 0.5; max_large_ratio 0.3; a large call costs 5x a small one. Target: >= 95% of always-large quality at <= 30% large calls.

| router | quality | vs always-large | large calls | relative cost | human | clarify | frontier | target |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| always_small | 2.772 | 126.1% | 0.0% | 0.20 | 0 | 0 | yes | met |
| always_large | 2.198 | 100.0% | 100.0% | 1.00 | 0 | 0 |  |  |
| rules | 2.586 | 117.6% | 30.2% | 0.44 | 0 | 0 |  |  |
| learned | 2.677 | 121.8% | 26.7% | 0.41 | 0 | 0 |  | met |
