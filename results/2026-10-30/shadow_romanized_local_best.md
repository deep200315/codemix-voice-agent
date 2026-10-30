### Shadow replay: `local_best` on `local_mlx` traffic

314 logged turns replayed (0 skipped, 0 candidate errors); 137 code-mixed caller turns. Agreement with the logged replies: action_match 0.91, emotion_match 0.32, text_overlap 0.04.

| | logged (`local_mlx`) | shadow (`local_best`) |
|---|---:|---:|
| Reply matches the caller's language mix | 12.7% | 48.7% |
| Pure English to a code-mixed caller | 5.1% | 2.9% |
| Policy violations | 0.0% | 0.0% |
| Escalated to a human | 5.4% | 0.0% |
| Cites a KB chunk | 32.8% | 81.5% |
| Schema syntax in the spoken text | 17.2% | 0.0% |
| Words per reply | 19.5 | 32.1 |
