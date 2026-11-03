Query forms for retrieval (BGE-M3, k=4 and the pipeline's k=6) on collections/eval/rag_queries.jsonl. Each query is the caller turn as heard; `as_heard` embeds it as written, `romanized` embeds `text/romanize.romanize(query)` (what retrieval used to get), `fused` embeds both in one batch and merges the top-20 of each by reciprocal-rank fusion (RRF, k=60) or by each chunk's best cosine (max). Latin-script slices are one search under every form, so their rows are identical across columns. Winner: `as_heard` (best or tied on every native-script slice except delivery Tamil (10 queries), where RRF does better on one query: MRR@4 0.900 vs 0.800, Recall@6 1.000 vs 0.950; best overall at both k; one embedding per turn), now the default `FaissRetrieverConfig.query_form`. Reproduce: `codemix eval-rag collections --query-form as_heard --query-form romanized --query-form fused --fusion rrf --fusion max --k 4 --k 6`.

## Retrieval by query form: collections (faiss:bge_m3:BAAI/bge-m3)

### k=4: Recall@4 / MRR@4

| slice | queries | as_heard | romanized | fused (rrf) | fused (max) |
|---|---:|---:|---:|---:|---:|
| all | 128 | 0.902 / 0.840 | 0.793 / 0.704 | 0.859 / 0.761 | 0.902 / 0.840 |
| devanagari | 24 | 0.938 / 0.910 | 0.521 / 0.413 | 0.771 / 0.656 | 0.938 / 0.910 |
| english | 19 | 0.895 / 0.772 | 0.895 / 0.772 | 0.895 / 0.772 | 0.895 / 0.772 |
| hinglish | 43 | 0.907 / 0.826 | 0.907 / 0.826 | 0.907 / 0.826 | 0.907 / 0.826 |
| tamil | 10 | 0.900 / 1.000 | 0.500 / 0.450 | 0.750 / 0.600 | 0.900 / 1.000 |
| tanglish | 18 | 0.833 / 0.759 | 0.833 / 0.759 | 0.833 / 0.759 | 0.833 / 0.759 |
| tenglish | 14 | 0.929 / 0.845 | 0.929 / 0.845 | 0.929 / 0.845 | 0.929 / 0.845 |

### k=6: Recall@6 / MRR@6

| slice | queries | as_heard | romanized | fused (rrf) | fused (max) |
|---|---:|---:|---:|---:|---:|
| all | 128 | 0.922 / 0.841 | 0.809 / 0.705 | 0.875 / 0.762 | 0.922 / 0.841 |
| devanagari | 24 | 0.958 / 0.910 | 0.521 / 0.413 | 0.771 / 0.656 | 0.958 / 0.910 |
| english | 19 | 0.947 / 0.781 | 0.947 / 0.781 | 0.947 / 0.781 | 0.947 / 0.781 |
| hinglish | 43 | 0.919 / 0.826 | 0.919 / 0.826 | 0.919 / 0.826 | 0.919 / 0.826 |
| tamil | 10 | 0.900 / 1.000 | 0.500 / 0.450 | 0.750 / 0.600 | 0.900 / 1.000 |
| tanglish | 18 | 0.861 / 0.759 | 0.861 / 0.759 | 0.861 / 0.759 | 0.861 / 0.759 |
| tenglish | 14 | 0.929 / 0.845 | 0.929 / 0.845 | 0.929 / 0.845 | 0.929 / 0.845 |
