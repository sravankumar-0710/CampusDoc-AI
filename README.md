# CampusDoc AI

**A local-first AI document assistant for university PDFs — built with Retrieval-Augmented Generation (RAG), exact page citations, optional local OCR, and grounding checks.**

Uploaded PDFs and vector indexes stay strictly on your own machine at runtime (no cloud LLM or embedding API calls). *(Note: this public GitHub repository contains only source code, tests, evaluation artifacts, and a synthetic sample PDF — never your uploaded documents.)*

---

## ✨ Features

- **Local-first & offline-capable**: Powered by **Ollama** running **`qwen2.5:3b`** (`<4B` parameters) and **`nomic-embed-text`** embeddings locally on `127.0.0.1:11434`.
- **Exact Page Citations + Grounding Audit**: Uses **PyMuPDF** with page-preserving chunking, verifies inline `[Page X]` references against retrieved sources, and runs a heuristic lexical + numeric overlap check to flag unsupported numbers.
- **Optional Local OCR**: Automatically detects scanned/image-only pages and runs **Tesseract OCR** via PyMuPDF when Tesseract is installed locally (otherwise displays clear install instructions).
- **Hybrid Retrieval (Vector + BM25)**: Combines **ChromaDB** cosine similarity (semantic meaning) with pure-Python **Okapi BM25** (exact course codes like `CS201`, rule numbers like `Rule 3.2`).
- **Anti-Hallucination Guardrails**:
  - Configurable **relevance gate** refuses to call the LLM if no retrieved passage is close enough.
  - Strict grounded prompt forces the exact fallback: *"I couldn't find this information in the uploaded document."*
  - **Citation audit** flags any page number mentioned by the LLM that wasn't actually in the retrieved context.
- **Persistent Local Cache**: Indexed PDFs are fingerprinted by content, chunking/embedding settings, and OCR settings (enabled state, language, and local Tesseract availability), so changing OCR setup re-indexes instead of reusing incompatible text.
- **Built-in Telemetry & Evaluation**: Tracks retrieval time, LLM time, total latency, and process RAM (`psutil`) in both the Streamlit UI and `eval/evaluate.py` (with A/B comparison via `eval/compare_runs.py`).

---

## 🧱 Architecture

```
PDF Upload (40+ pages)
   │
   ▼
PyMuPDF (src/pdf_processor.py) ──► Clean text + preserve exact 1-indexed pages + scan check
   │
   ▼
Page-Preserving Chunker (src/chunker.py) ──► Overlapping paragraph/sentence chunks
   │
   ▼
Ollama nomic-embed-text + ChromaDB (src/vector_store.py) ──► Persistent local vector cache
   │
   ▼
Hybrid Retriever (Vector + BM25 in src/bm25.py) ──► Top-k ranked passages with scores
   │
   ▼
Relevance Gate (src/rag_pipeline.py) ──► If below threshold → immediate grounded refusal
   │
   ▼
Ollama qwen2.5:3b (src/llm_client.py) ──► Strict prompt + [Page X] citation audit
   │
   ▼
Streamlit UI (app.py) ──► Answer + cited page badges + expandable source quotes + metrics
```

---

## 🚀 Quickstart (Windows)

Your machine check detected **Python 3.11** and an **NVIDIA GeForce RTX 2050 (4 GB VRAM)** — ideal for `qwen2.5:3b` + `nomic-embed-text`.

### Option A: Automated helper
```powershell
.\setup.ps1
```

### Option B: Manual steps
```powershell
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Install Ollama (if not already installed)
winget install --id Ollama.Ollama -e

# 3. Pull local models (LLM is <4B parameters)
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# 4. (Optional) Generate a 44-page sample university handbook for instant testing
python -m src.sample_pdf

# 5. Launch the web UI
streamlit run app.py
```

### macOS / Linux setup
```bash
chmod +x setup.sh && ./setup.sh
# Or manually:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Install Ollama: https://ollama.com/download (or on macOS: brew install ollama)
ollama serve &
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# Optional: enable local OCR for scanned PDFs
# macOS: brew install tesseract
# Ubuntu/Debian: sudo apt install tesseract-ocr

streamlit run app.py
```

*Note on code extraction:* Broad prompts like *"show me the source code"* use a syntax-density heuristic (covering Python, Java, JS/TS, C/C++, Go, Rust, SQL, and shell scripts) to surface the densest code-like chunks verbatim. It is capped at `max(top_k, 8)` excerpts and is best demonstrated on code-heavy lab reports/PDFs (the bundled university handbook contains academic regulations, not source code).

### Optional Windows OCR
```powershell
winget install --id UB-Mannheim.TesseractOCR -e
```

---

## End-to-end Ollama smoke test

Run this quick check after installing Ollama and pulling both models to verify embeddings, ChromaDB storage, retrieval, LLM generation, and grounded refusal end-to-end:

```powershell
python -c "from src.config import RAGConfig; from src.rag_pipeline import CampusRAGPipeline; p=CampusRAGPipeline(RAGConfig()); idx,_=p.index_pdf('sample_docs/AI_DS_Academic_Handbook_Sample.pdf'); r1=p.ask(idx.collection_name,'What is the minimum attendance requirement?'); r2=p.ask(idx.collection_name,'What is the university hostel fee?'); print('Answerable:', r1.answer, '| cited:', r1.cited_pages, '| refusal:', r1.is_refusal); print('Unanswerable:', r2.answer, '| refusal:', r2.is_refusal)"
```

---

## Evaluation (25 Questions + A/B Comparison)

A starter 25-question benchmark (**10 easy, 10 hard, 5 unanswerable**) is provided at `eval/questions_sample.json` for the sample 44-page handbook. For your official submission, replace or duplicate it with questions tied to your real public 40+ page university PDF.

Run **two experiments differing in one component** (e.g., pure vector search vs hybrid vector + BM25):

```powershell
# Run A (Baseline): Vector-only retrieval without relevance gate
python -m eval.evaluate `
  --pdf sample_docs/AI_DS_Academic_Handbook_Sample.pdf `
  --questions eval/questions_sample.json `
  --run-name baseline_vector `
  --retrieval-mode vector `
  --min-similarity 0.55 `
  --no-gate

# Run B (Improved): Hybrid (Vector + BM25) retrieval with relevance gate
python -m eval.evaluate `
  --pdf sample_docs/AI_DS_Academic_Handbook_Sample.pdf `
  --questions eval/questions_sample.json `
  --run-name improved_hybrid `
  --retrieval-mode hybrid `
  --min-similarity 0.55

# Compare both runs side-by-side and generate a markdown report
python -m eval.compare_runs `
  eval/results/baseline_vector_summary.json `
  eval/results/improved_hybrid_summary.json `
  --out eval/results/comparison_report.md
```

Metrics recorded automatically in `eval/results/`:
- Overall, Easy, and Hard accuracy. An answerable response must be non-refusal, reach 60% keyword recall, cite an expected page (when provided) with no unverified citations, and contain no unsupported numeric claims; unanswerable questions must be refused. This is a heuristic, not human-graded entailment.
- Unanswerable refusal rate
- Retrieval hit rate `@top_k`
- **Hallucination rate** (answering unanswerables, citing non-retrieved pages, or making unsupported numeric claims)
- Mean/median retrieval time, LLM generation time, and total latency (seconds)
- Average & peak Python process RAM (MB)

The checked-in benchmark results predate this stricter accuracy rule and are labeled as historical; rerun both commands to produce comparable results under the current evaluator.

---

## 🧪 Running Unit Tests

Core non-LLM logic (cleaning, chunking, page preservation, BM25, score fusion, gating, citation audit, refusal detection) can be tested without Ollama running:

```powershell
python -m unittest discover -s tests -v
```

---

## 📁 Project Structure

```
Document Analyse AI/
├── app.py                     # Streamlit UI
├── requirements.txt           # Python dependencies
├── setup.ps1                  # Windows setup helper
├── src/
│   ├── config.py              # Central RAGConfig, model defaults, paths
│   ├── pdf_processor.py       # PyMuPDF page-by-page extraction + cleaning
│   ├── chunker.py             # Page-preserving recursive chunker
│   ├── bm25.py                # Pure-Python Okapi BM25 keyword scorer
│   ├── vector_store.py        # ChromaDB + Ollama embeddings + hybrid fusion
│   ├── llm_client.py          # Ollama REST client + grounded prompt + citation audit
│   ├── rag_pipeline.py        # Orchestrator + relevance gate + RAM/latency metrics
│   └── sample_pdf.py          # Optional 44-page sample handbook generator
├── eval/
│   ├── questions_sample.json  # 25-question template (10 easy, 10 hard, 5 unanswerable)
│   ├── evaluate.py            # Automated evaluation runner (Pandas CSV + JSON)
│   ├── compare_runs.py        # Side-by-side A/B comparison generator
│   └── results/               # Saved CSV/JSON runs & BENCHMARK_REPORT.md
├── sample_docs/
│   └── AI_DS_Academic_Handbook_Sample.pdf  # 44-page demo handbook
└── tests/
    └── test_pipeline.py       # Unit tests for core pipeline logic
```

---

## 🛠️ Troubleshooting

- **Ollama shows "offline" in the sidebar:** Run `ollama serve` in a terminal (or open the Ollama desktop app) and verify with `ollama list` that both `qwen2.5:3b` and `nomic-embed-text` appear.
- **Valid questions return "I couldn't find this information":** Open **Retrieval & grounding** in the sidebar and either lower **Min cosine similarity** (e.g., `0.48` → `0.35`) or toggle **Relevance gate** OFF so every question goes straight to Ollama.
- **Slow first answer:** Ollama loads `qwen2.5:3b` into memory on the first question (`~10–20s`); subsequent questions run in **`~2–4s`** on a 4 GB GPU.
- **Scanned PDFs:** Install Tesseract OCR (`UB-Mannheim.TesseractOCR` on Windows, `tesseract-ocr` on Linux, `tesseract` on macOS), then reopen or upload the PDF again to extract text locally.
- **OCR cache changes:** Re-upload or reopen the PDF after changing OCR enablement, language, or Tesseract installation; the cache key now distinguishes those extraction settings automatically.
- **Relevance threshold calibration:** The default `min_similarity` (`0.50` in `src/config.py`) is a heuristic tuned for `nomic-embed-text`. Adjust it per PDF/embedding model in the sidebar or pass `--min-similarity` to `eval/evaluate.py`.

---

## 🔐 Privacy Note

- Uploaded PDFs and ChromaDB vectors stay strictly inside `data/` (gitignored).
- Zero external LLM or embedding API calls are made — only local `http://127.0.0.1:11434`.
