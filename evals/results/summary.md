| Configuration | Recall@5 | MRR@5 | Retrieval p50 | Faithfulness | Answer correctness | Tool accuracy | End-to-end p50 | Cost / query |
|---|---|---|---|---|---|---|---|---|
| Vector search only | 90.0% | 0.769 | 14 ms | 0.91 | 0.63 | 93.3% | 3.9 s | $0.00000 |
| Hybrid search (dense + BM25, RRF) | 94.3% | 0.774 | 66 ms | 0.94 | 0.63 | 90.8% | 3.8 s | $0.00000 |
| Hybrid + cross-encoder reranker | 95.7% | 0.814 | 737 ms | 0.96 | 0.66 | 94.2% | 5.0 s | $0.00000 |
