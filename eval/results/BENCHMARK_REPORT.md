# CampusDoc AI — Evaluation Benchmark Report

**Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM), Windows, Python 3.11  
**Models:** `qwen2.5:3b` (`<4B` params, Ollama) + `nomic-embed-text` (768-dim, 100% GPU)  
**Document:** `sample_docs/AI_DS_Academic_Handbook_Sample.pdf` (44 pages, 5,560 words, 77 chunks, indexed in **3.98s**)  
**Benchmark:** `eval/questions_sample.json` — 25 questions (**10 easy, 10 hard, 5 unanswerable**)

> **Methodology & Limitations (Read Before Citing `84%`):**
> - The 25 questions target the **synthetic 44-page sample handbook**, not an independent public university PDF.
> - The `84%` shown below is a **historical keyword-recall/refusal score** from an earlier evaluator. Citation and unsupported-number flags were recorded separately and did not affect that score, so it is not the accuracy score produced by the current evaluator.
> - The current evaluator counts an answerable response as correct only when it is not a refusal, reaches keyword recall `>= 0.60`, cites an expected page (when provided) without unverified citations, and has no unsupported numeric claims. This remains a heuristic, not human grading or neural NLI. Re-run the benchmark to get a score under this updated rule.
> - `improved_hybrid_v3` used `--min-similarity 0.55` (calibrated specifically for `nomic-embed-text` on this handbook). The runtime default in `src/config.py` (`DEFAULT_MIN_SIMILARITY = 0.50`) is intentionally slightly lower to avoid over-blocking unknown PDFs.
> - This saved report has not been rerun with the current scoring rule; its accuracy values are retained only as historical results.

---

## 1. Final Comparison (Baseline vs. Improved)

| Run | Configuration | Legacy Overall Acc.* | Easy | Hard | Unans. Refusal | Retrieval Hit@5 | Keyword Recall | Citation Flags | Avg Latency | Peak RAM |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_vector` | Vector-only, no gate, v1 strict prompt | 32% | 20% | 10% | **100%** | 95% | 16.7% | 0 / 25 | 9.52s *(cold 1st call)* | 157.2 MB |
| **`improved_hybrid_v3`** | **Hybrid (Vector + BM25), gate `0.55`, `<source page="X">` prompt** | **84%** | **70%** | **90%** | **100%** | **100%** | **82.5%** | 2 / 25 | **2.28s** | 171.4 MB |

*\*Historical scoring rule: keyword recall >= 0.60 & not refused (answerable), or properly refused (unanswerable). It did not gate on citation or numeric flags; do not compare this accuracy directly with current evaluator results.*

---

## 2. Key Findings & Failure Analysis

1. **Hybrid retrieval raised Hit@5 (`95% → 100%`):** Vector-only missed `E06` (*third semester subjects*, page 12); adding Okapi BM25 raised retrieval hit rate to `20/20`.
2. **Prompt structure mattered most for `<4B` models:** Repeating the exact refusal sentence at the end of the user prompt caused `qwen2.5:3b` to over-refuse. Moving the refusal rule solely into `SYSTEM_PROMPT` and wrapping passages in `<source page="X"> (SOURCE PAGE: X)` eliminated most false refusals.
3. **Honest edge cases in `improved_hybrid_v3`:**
   - `E04` (*"A+ corresponds to 9 grade points. [Page 7]"*): factually accurate, flagged only because the keyword list also expected `"80"`.
   - `H01` and `H06`: factually accurate, but cited the wrong page (`[Page 3]` instead of `[Page 5]`, `[Page 12]` instead of `[Page 3]`) — caught by our page-citation audit.
   - `E05`: echoed `[Page 9]` only (omitted text).
   - `E06` and `H02`: over-refused despite pages 12 and 6 being retrieved.

---

## 3. Kept Artifacts

- [baseline_vector.csv](baseline_vector.csv) / [baseline_vector_summary.json](baseline_vector_summary.json)
- [improved_hybrid_v3.csv](improved_hybrid_v3.csv) / [improved_hybrid_v3_summary.json](improved_hybrid_v3_summary.json)
- [comparison_final_ab.md](comparison_final_ab.md) (`baseline_vector` vs `improved_hybrid_v3`)
