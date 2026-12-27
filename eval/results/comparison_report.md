# Evaluation Comparison: `baseline_vector` vs `improved_hybrid`

| Metric                    |   baseline_vector |   improved_hybrid |   Delta (B - A) | Outcome   |
|:--------------------------|------------------:|------------------:|----------------:|:----------|
| Overall Accuracy          |            0.32   |             0.4   |          0.08   | improved  |
| Easy Accuracy             |            0.2    |             0.5   |          0.3    | improved  |
| Hard Accuracy             |            0.1    |             0     |         -0.1    | regressed |
| Unanswerable Refusal Rate |            1      |             1     |          0      | same      |
| Retrieval Hit Rate @k     |            0.95   |             1     |          0.05   | improved  |
| Avg Keyword Recall        |            0.1667 |             0.25  |          0.0833 | improved  |
| Hallucination Rate        |            0      |             0     |          0      | same      |
| Avg Latency (s)           |            9.518  |             1.865 |         -7.653  | improved  |
| Peak RAM (MB)             |          157.2    |           171.7   |         14.5    | regressed |

- **Run A config**: `{"llm_model": "qwen2.5:3b", "embed_model": "nomic-embed-text", "chunk_size": 800, "chunk_overlap": 150, "top_k": 5, "retrieval_mode": "vector", "vector_weight": 0.65, "bm25_weight": 0.35, "min_similarity": 0.55, "use_relevance_gate": false, "temperature": 0.1, "max_tokens": 512, "num_ctx": 4096}`
- **Run B config**: `{"llm_model": "qwen2.5:3b", "embed_model": "nomic-embed-text", "chunk_size": 800, "chunk_overlap": 150, "top_k": 5, "retrieval_mode": "hybrid", "vector_weight": 0.65, "bm25_weight": 0.35, "min_similarity": 0.55, "use_relevance_gate": true, "temperature": 0.1, "max_tokens": 512, "num_ctx": 4096}`