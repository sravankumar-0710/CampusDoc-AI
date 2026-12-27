# CampusDoc AI — Evaluation Benchmark Report

**Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM), Windows, Python 3.11  
**Models:** `qwen2.5:3b` (`<4B` params, Ollama) + `nomic-embed-text` (768-dim, 100% GPU)  
**Document:** `sample_docs/AI_DS_Academic_Handbook_Sample.pdf` (44 pages, 5,560 words, 77 chunks, indexed in **3.98s**)  
**Benchmark:** `eval/questions_sample.json` — 25 questions (**10 easy, 10 hard, 5 unanswerable**)

> *Note: This benchmark runs against the included 44-page synthetic sample handbook. Replace `--pdf` and `--questions` when submitting against your chosen public 40+ page university PDF.*

---

## 1. Experiment Progression

| Run | Single Change | Overall Acc. | Easy | Hard | Unans. Refusal | Retrieval Hit@5 | Keyword Recall | Citation Flags | Avg Latency | Peak RAM |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_vector` | Vector-only, no gate, v1 strict prompt | 32% | 20% | 10% | **100%** | 95% | 16.7% | 0 / 25 | 9.52s *(cold 1st call)* | 157.2 MB |
| `improved_hybrid` | Switched to **Hybrid (Vector + BM25)** + calibrated gate (`0.55`) | 40% | 50% | 0% | **100%** | **100%** | 25.0% | 0 / 25 | **1.87s** | 171.7 MB |
| **`improved_hybrid_v3`** | **Unambiguous `<source page="X">` prompt** (fixed 3B over-refusal) | **84%** | **70%** | **90%** | **100%** | **100%** | **82.5%** | 2 / 25 | 2.28s | 171.4 MB |

---

## 2. Key Findings

1. **Hybrid retrieval eliminated misses (`95% → 100%` Hit@5):** Vector-only missed `E06` (*third semester subjects*, page 12). Adding Okapi BM25 raised Hit@5 to **20/20 (100%)**.
2. **Calibrating the relevance gate matters:** With `nomic-embed-text` on this handbook, the lowest answerable `top_vec` was `0.615` and the highest unanswerable `top_vec` was `0.543`. Setting `min_similarity=0.55` blocked all 5 unanswerable questions in **0.62–0.79s** without calling the LLM.
3. **Small-LLM prompt engineering produced the biggest accuracy jump (`40% → 84%`, Hard `0% → 90%`):** Repeating the exact refusal sentence at the bottom of the user prompt caused `qwen2.5:3b` to over-refuse even when Passage #1 contained the exact answer. Moving the refusal rule solely into `SYSTEM_PROMPT` and wrapping passages in `<source page="X"> (SOURCE PAGE: X)` fixed that immediately.
4. **Honest failure analysis of `improved_hybrid_v3`:**
   - `E04` (*"A+ corresponds to 9 grade points. [Page 7]"*): factually correct — keyword checker also required `"80"` (percentage wasn't asked).
   - `H01` and `H06`: factually accurate answers, but the **citation audit flagged wrong page citations** (`[Page 3]` instead of `[Page 5]`, `[Page 12]` instead of `[Page 3]`).
   - `E05`: echoed `[Page 9]` only (right page, omitted answer text).
   - `E06` and `H02`: over-refused despite pages 12 and 6 being retrieved.

---

## 3. Raw Result Files

- [baseline_vector.csv](baseline_vector.csv) / [baseline_vector_summary.json](baseline_vector_summary.json)
- [improved_hybrid.csv](improved_hybrid.csv) / [improved_hybrid_summary.json](improved_hybrid_summary.json)
- [improved_hybrid_v3.csv](improved_hybrid_v3.csv) / [improved_hybrid_v3_summary.json](improved_hybrid_v3_summary.json)
- [comparison_final_ab.md](comparison_final_ab.md) (`improved_hybrid` vs `improved_hybrid_v3`)
- [comparison_report.md](comparison_report.md) (`baseline_vector` vs `improved_hybrid`)
