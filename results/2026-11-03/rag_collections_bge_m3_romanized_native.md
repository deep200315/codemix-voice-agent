Native-script queries (Devanagari, Telugu, Tamil) of scenarios/collections/eval/rag_queries.jsonl after `text/romanize.romanize`, i.e. the text the live pipeline retrieves with (the dialogue manager romanizes caller turns before retrieval). Compare the same slices in rag_collections_bge_m3_ta.md (native script). Queries file: built in a scratch dir from the jsonl by romanizing the query field; reproduce with `codemix eval-rag collections --queries <that file>`.

## Retrieval: collections (faiss:bge_m3:BAAI/bge-m3)

| slice | queries | Recall@4 | Hit@4 | MRR@4 |
|---|---:|---:|---:|---:|
| all | 34 | 0.515 | 0.529 | 0.424 |
| devanagari | 24 | 0.521 | 0.542 | 0.413 |
| tamil | 10 | 0.500 | 0.500 | 0.450 |
