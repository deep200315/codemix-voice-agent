### Drift check

Reference: `data/drift/reference_synth_train.json`. Window: `data/traffic/mucs_local_mlx.jsonl` (314 turns). Status: **ALERT**.

| feature | statistic | value | p-value | n ref | n window | status |
|---|---|---|---|---|---|---|
| indic_share | psi | 4.6711 | - | 2150 | 314 | alert |
| utterance_length | psi | 1.7563 | - | 2150 | 314 | alert |
| lang | psi | 4.5882 | - | 2150 | 314 | alert |
| intent | psi | 0.6104 | - | 2150 | 314 | alert |
| embedding | mmd | 0.0822 | 0.0020 | 256 | 256 | alert |

- alert: indic_share: PSI 4.671 > 0.2
- alert: utterance_length: PSI 1.756 > 0.2
- alert: lang: PSI 4.588 > 0.2
- alert: intent: PSI 0.610 > 0.2
- alert: embedding: MMD² 0.0822, p 0.0020 < 0.01
