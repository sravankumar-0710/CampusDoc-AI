# Evaluation Comparison: `baseline_vector` vs `improved_hybrid_v3`

> Historical run artifacts. The reported accuracy used the earlier keyword-recall/refusal-only score; citation and unsupported-number flags were separate. Current evaluator results use stricter grounding requirements and should be produced by rerunning both commands.

| Metric                    |   baseline_vector |   improved_hybrid_v3 |   Delta (B - A) | Outcome   |
|:--------------------------|------------------:|---------------------:|----------------:|:----------|
| Overall Accuracy          |            0.32   |                0.84  |          0.52   | improved  |
| Easy Accuracy             |            0.2    |                0.7   |          0.5    | improved  |
| Hard Accuracy             |            0.1    |                0.9   |          0.8    | improved  |
| Unanswerable Refusal Rate |            1      |                1     |          0      | same      |
| Retrieval Hit Rate @k     |            0.95   |                1     |          0.05   | improved  |
| Avg Keyword Recall        |            0.1667 |                0.825 |          0.6583 | improved  |
| Hallucination Rate        |            0      |                0.08  |          0.08   | regressed |
| Avg Latency (s)           |            9.518  |                2.284 |         -7.234  | improved  |
| Peak RAM (MB)             |          157.2    |              171.4   |         14.2    | regressed |

- **Run A config**: `{"llm_model": "qwen2.5:3b", "embed_model": "nomic-embed-text", "chunk_size": 800, "chunk_overlap": 150, "top_k": 5, "retrieval_mode": "vector", "vector_weight": 0.65, "bm25_weight": 0.35, "min_similarity": 0.55, "use_relevance_gate": false, "temperature": 0.1, "max_tokens": 512, "num_ctx": 4096}`
- **Run B config**: `{"llm_model": "qwen2.5:3b", "embed_model": "nomic-embed-text", "chunk_size": 800, "chunk_overlap": 150, "top_k": 5, "retrieval_mode": "hybrid", "vector_weight": 0.65, "bm25_weight": 0.35, "min_similarity": 0.55, "use_relevance_gate": true, "temperature": 0.1, "max_tokens": 512, "num_ctx": 4096}`