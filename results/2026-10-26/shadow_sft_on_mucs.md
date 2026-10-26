### Shadow replay: `local_mlx_sft` on `local_mlx` traffic

314 logged turns replayed (0 skipped, 0 candidate errors); 305 code-mixed caller turns. Agreement with the logged replies: action_match 0.93, emotion_match 0.48, text_overlap 0.08.

| | logged (`local_mlx`) | shadow (`local_mlx_sft`) |
|---|---:|---:|
| Reply matches the caller's language mix | 79.0% | 90.8% |
| Pure English to a code-mixed caller | 3.9% | 2.6% |
| Policy violations | 0.0% | 0.0% |
| Escalated to a human | 5.4% | 0.0% |
| Cites a KB chunk | 32.8% | 45.5% |
| Schema syntax in the spoken text | 17.2% | 0.0% |
| Words per reply | 19.5 | 24.3 |
