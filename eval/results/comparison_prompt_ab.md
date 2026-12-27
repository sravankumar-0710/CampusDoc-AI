# Evaluation Comparison: `improved_hybrid` vs `improved_hybrid_v2`

| Metric                    |   improved_hybrid |   improved_hybrid_v2 |   Delta (B - A) | Outcome   |
|:--------------------------|------------------:|---------------------:|----------------:|:----------|
| Overall Accuracy          |             0.4   |               0.76   |          0.36   | improved  |
| Easy Accuracy             |             0.5   |               0.7    |          0.2    | improved  |
| Hard Accuracy             |             0     |               0.7    |          0.7    | improved  |
| Unanswerable Refusal Rate |             1     |               1      |          0      | same      |
| Retrieval Hit Rate @k     |             1     |               1      |          0      | same      |
| Avg Keyword Recall        |             0.25  |               0.7417 |          0.4917 | improved  |
| Hallucination Rate        |             0     |               0.12   |          0.12   | regressed |
| Avg Latency (s)           |             1.865 |               1.773  |         -0.092  | improved  |
| Peak RAM (MB)             |           171.7   |             171.4    |         -0.3    | improved  |

- **Run A config**: `{"llm_model": "qwen2.5:3b", "embed_model": "nomic-embed-text", "chunk_size": 800, "chunk_overlap": 150, "top_k": 5, "retrieval_mode": "hybrid", "vector_weight": 0.65, "bm25_weight": 0.35, "min_similarity": 0.55, "use_relevance_gate": true, "temperature": 0.1, "max_tokens": 512, "num_ctx": 4096}`
- **Run B config**: `{"llm_model": "qwen2.5:3b", "embed_model": "nomic-embed-text", "chunk_size": 800, "chunk_overlap": 150, "top_k": 5, "retrieval_mode": "hybrid", "vector_weight": 0.65, "bm25_weight": 0.35, "min_similarity": 0.55, "use_relevance_gate": true, "temperature": 0.1, "max_tokens": 512, "num_ctx": 4096}`