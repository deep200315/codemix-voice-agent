Native-script queries (Devanagari, Telugu, Tamil) of scenarios/delivery/eval/rag_queries.jsonl after `text/romanize.romanize`, i.e. the text the live pipeline retrieves with (the dialogue manager romanizes caller turns before retrieval). Compare the same slices in rag_delivery_bge_m3_ta.md (native script). Queries file: built in a scratch dir from the jsonl by romanizing the query field; reproduce with `codemix eval-rag delivery --queries <that file>`.

## Retrieval: delivery (faiss:bge_m3:BAAI/bge-m3)

| slice | queries | Recall@4 | Hit@4 | MRR@4 |
|---|---:|---:|---:|---:|
| all | 36 | 0.681 | 0.694 | 0.498 |
| devanagari | 16 | 0.500 | 0.500 | 0.339 |
| tamil | 10 | 0.800 | 0.800 | 0.617 |
| telugu | 10 | 0.850 | 0.900 | 0.633 |
