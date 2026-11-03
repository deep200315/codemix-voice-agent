Query forms for retrieval (BGE-M3, k=4 and the pipeline's k=6) on delivery/eval/rag_queries.jsonl. Each query is the caller turn as heard; `as_heard` embeds it as written, `romanized` embeds `text/romanize.romanize(query)` (what retrieval used to get), `fused` embeds both in one batch and merges the top-20 of each by reciprocal-rank fusion (RRF, k=60) or by each chunk's best cosine (max). Latin-script slices are one search under every form, so their rows are identical across columns. Winner: `as_heard` (best or tied on every native-script slice except delivery Tamil (10 queries), where RRF does better on one query: MRR@4 0.900 vs 0.800, Recall@6 1.000 vs 0.950; best overall at both k; one embedding per turn), now the default `FaissRetrieverConfig.query_form`. Reproduce: `codemix eval-rag delivery --query-form as_heard --query-form romanized --query-form fused --fusion rrf --fusion max --k 4 --k 6`.

## Retrieval by query form: delivery (faiss:bge_m3:BAAI/bge-m3)

### k=4: Recall@4 / MRR@4

| slice | queries | as_heard | romanized | fused (rrf) | fused (max) |
|---|---:|---:|---:|---:|---:|
| all | 110 | 0.918 / 0.786 | 0.836 / 0.662 | 0.891 / 0.738 | 0.914 / 0.778 |
| devanagari | 16 | 0.906 / 0.906 | 0.500 / 0.339 | 0.781 / 0.578 | 0.906 / 0.865 |
| english | 17 | 1.000 / 0.912 | 1.000 / 0.912 | 1.000 / 0.912 | 1.000 / 0.912 |
| hinglish | 26 | 0.885 / 0.683 | 0.885 / 0.683 | 0.885 / 0.683 | 0.885 / 0.683 |
| tamil | 10 | 0.950 / 0.800 | 0.800 / 0.617 | 0.950 / 0.900 | 0.950 / 0.783 |
| tanglish | 17 | 0.912 / 0.686 | 0.912 / 0.686 | 0.912 / 0.686 | 0.912 / 0.686 |
| telugu | 10 | 0.950 / 0.900 | 0.850 / 0.633 | 0.850 / 0.800 | 0.900 / 0.900 |
| tenglish | 14 | 0.857 / 0.714 | 0.857 / 0.714 | 0.857 / 0.714 | 0.857 / 0.714 |

### k=6: Recall@6 / MRR@6

| slice | queries | as_heard | romanized | fused (rrf) | fused (max) |
|---|---:|---:|---:|---:|---:|
| all | 110 | 0.945 / 0.789 | 0.882 / 0.671 | 0.927 / 0.742 | 0.941 / 0.782 |
| devanagari | 16 | 0.938 / 0.906 | 0.594 / 0.361 | 0.812 / 0.578 | 0.938 / 0.865 |
| english | 17 | 1.000 / 0.912 | 1.000 / 0.912 | 1.000 / 0.912 | 1.000 / 0.912 |
| hinglish | 26 | 0.981 / 0.698 | 0.981 / 0.698 | 0.981 / 0.698 | 0.981 / 0.698 |
| tamil | 10 | 0.950 / 0.800 | 0.900 / 0.637 | 1.000 / 0.900 | 0.950 / 0.783 |
| tanglish | 17 | 0.912 / 0.686 | 0.912 / 0.686 | 0.912 / 0.686 | 0.912 / 0.686 |
| telugu | 10 | 0.950 / 0.900 | 0.850 / 0.633 | 0.900 / 0.800 | 0.900 / 0.900 |
| tenglish | 14 | 0.857 / 0.714 | 0.857 / 0.714 | 0.857 / 0.714 | 0.857 / 0.714 |
