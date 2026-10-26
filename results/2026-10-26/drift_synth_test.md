### Drift check

Reference: `data/drift/reference_synth_train.json`. Window: `data/synth/test.jsonl` (379 turns). Status: ok.

| feature | statistic | value | p-value | n ref | n window | status |
|---|---|---|---|---|---|---|
| indic_share | psi | 0.0277 | - | 2150 | 379 | ok |
| utterance_length | psi | 0.0230 | - | 2150 | 379 | ok |
| lang | psi | 0.0080 | - | 2150 | 379 | ok |
| intent | psi | 0.0197 | - | 2150 | 379 | ok |
| embedding | mmd | 0.0001 | 0.3333 | 256 | 256 | ok |
