"""Automated RAG evaluation harness for CampusDoc AI.

Runs a JSON benchmark (e.g., 10 easy, 10 hard, 5 unanswerable questions),
scores retrieval hit rate, keyword accuracy, refusal accuracy, hallucination
rate, latency, and RAM usage, then saves CSV + JSON reports via Pandas.

Examples:
    # Baseline: vector-only search without relevance gate
    python -m eval.evaluate --pdf sample_docs/AI_DS_Academic_Handbook_Sample.pdf \
        --questions eval/questions_sample.json --run-name baseline_vector \
        --retrieval-mode vector --no-gate

    # Improved: hybrid (vector + BM25) search with relevance gate
    python -m eval.evaluate --pdf sample_docs/AI_DS_Academic_Handbook_Sample.pdf \
        --questions eval/questions_sample.json --run-name improved_hybrid \
        --retrieval-mode hybrid --min-similarity 0.55
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.config import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_OLLAMA_HOST,
    EVAL_RESULTS_DIR,
    RAGConfig,
)
from src.rag_pipeline import CampusRAGPipeline


def keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    """Fraction of expected ground-truth keywords found (case-insensitive) in answer."""
    if not expected_keywords:
        return 1.0
    lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lower)
    return hits / len(expected_keywords)


def citation_is_valid(
    cited_pages: list[int],
    unverified_citations: list[int],
    expected_pages: set[int],
) -> bool:
    """Require a verified citation, matching expected pages when they are known."""
    return (
        bool(cited_pages)
        and not unverified_citations
        and (not expected_pages or bool(expected_pages.intersection(cited_pages)))
    )


def answerable_answer_is_correct(
    *,
    is_refusal: bool,
    keyword_score: float,
    citation_valid: bool,
    unsupported_numbers: list[str],
) -> bool:
    """Score answerable responses on recall and grounding, not keyword recall alone."""
    return (
        not is_refusal
        and keyword_score >= 0.60
        and citation_valid
        and not unsupported_numbers
    )


def evaluate_run(
    pdf_path: Path,
    questions_path: Path,
    run_name: str,
    config: RAGConfig,
    overwrite_index: bool = False,
) -> tuple[pd.DataFrame, dict]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    pipeline = CampusRAGPipeline(config=config)

    print(f"[eval:{run_name}] Indexing PDF: {pdf_path}")
    indexed, _ = pipeline.index_pdf(pdf_path, overwrite=overwrite_index)
    print(
        f"[eval:{run_name}] Ready ({indexed.total_pages} pages, {indexed.chunk_count} chunks, "
        f"cached={indexed.from_cache}, {indexed.index_time_sec}s)"
    )

    records: list[dict] = []
    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        category = item["category"]
        q = item["question"]
        expected_pages = set(item.get("expected_pages", []))
        expected_kws = item.get("expected_keywords", [])
        answerable = bool(item.get("answerable", category != "unanswerable"))

        resp = pipeline.ask(indexed.collection_name, q)
        retrieved_pages = [s.page_number for s in resp.sources]
        retrieval_hit = (
            bool(expected_pages.intersection(retrieved_pages)) if answerable and expected_pages else None
        )
        kw_score = keyword_recall(resp.answer, expected_kws) if answerable else None
        citation_valid = (
            citation_is_valid(
                resp.cited_pages,
                resp.unverified_citations,
                expected_pages,
            )
            if answerable
            else None
        )

        if answerable:
            is_correct = answerable_answer_is_correct(
                is_refusal=resp.is_refusal,
                keyword_score=kw_score or 0.0,
                citation_valid=bool(citation_valid),
                unsupported_numbers=resp.unsupported_numbers,
            )
            is_hallucination = (
                bool(resp.unverified_citations) or bool(resp.unsupported_numbers)
            )
        else:
            # Unanswerable: must refuse! Answering with facts is a hallucination.
            is_correct = resp.is_refusal
            is_hallucination = not resp.is_refusal

        records.append(
            {
                "run_name": run_name,
                "id": qid,
                "category": category,
                "answerable": answerable,
                "question": q,
                "answer": resp.answer,
                "expected_pages": sorted(expected_pages),
                "retrieved_pages": retrieved_pages,
                "cited_pages": resp.cited_pages,
                "unverified_citations": resp.unverified_citations,
                "unsupported_numbers": resp.unsupported_numbers,
                "lexical_overlap": resp.lexical_overlap,
                "retrieval_hit": retrieval_hit,
                "keyword_recall": round(kw_score, 3) if kw_score is not None else None,
                "citation_valid": citation_valid,
                "unsupported_numbers_clear": not resp.unsupported_numbers if answerable else None,
                "is_refusal": resp.is_refusal,
                "is_correct": is_correct,
                "is_hallucination": is_hallucination,
                "gated_out": resp.metrics.gated_out,
                "top_vector_score": resp.metrics.top_vector_score,
                "top_combined_score": resp.metrics.top_combined_score,
                "retrieval_time_sec": resp.metrics.retrieval_time_sec,
                "generation_time_sec": resp.metrics.generation_time_sec,
                "total_time_sec": resp.metrics.total_time_sec,
                "process_ram_mb": resp.metrics.process_ram_mb,
            }
        )
        status = "PASS" if is_correct else "FAIL"
        hall_tag = " [HALLUCINATION]" if is_hallucination else ""
        print(f"  [{idx:02d}/{len(questions):02d}] {qid} ({category:12s}) {status}{hall_tag} ({resp.metrics.total_time_sec:.2f}s)")

    df = pd.DataFrame(records)
    answerable_df = df[df["answerable"]]
    unanswerable_df = df[~df["answerable"]]
    ret_df = df[df["retrieval_hit"].notna()]

    summary = {
        "run_name": run_name,
        "pdf": str(pdf_path),
        "config": config.to_dict(),
        "total_questions": int(len(df)),
        "overall_accuracy": round(float(df["is_correct"].mean()), 4),
        "easy_accuracy": round(float(df[df["category"] == "easy"]["is_correct"].mean()), 4)
        if (df["category"] == "easy").any()
        else None,
        "hard_accuracy": round(float(df[df["category"] == "hard"]["is_correct"].mean()), 4)
        if (df["category"] == "hard").any()
        else None,
        "unanswerable_refusal_rate": round(float(unanswerable_df["is_refusal"].mean()), 4)
        if len(unanswerable_df)
        else None,
        "retrieval_hit_rate": round(float(ret_df["retrieval_hit"].mean()), 4)
        if len(ret_df)
        else None,
        "avg_keyword_recall": round(float(answerable_df["keyword_recall"].mean()), 4)
        if len(answerable_df)
        else None,
        "hallucination_count": int(df["is_hallucination"].sum()),
        "hallucination_rate": round(float(df["is_hallucination"].mean()), 4),
        "avg_lexical_overlap": round(float(answerable_df["lexical_overlap"].mean()), 4)
        if len(answerable_df) and "lexical_overlap" in answerable_df
        else None,
        "unsupported_number_flags": int(df["unsupported_numbers"].apply(bool).sum())
        if "unsupported_numbers" in df
        else 0,
        "scoring_note": (
            "Answerable: non-refusal, keyword recall >= 0.60, at least one verified "
            "citation (on an expected page when provided), and no unsupported numeric "
            "claims. Unanswerable: correct refusal. Heuristic, not human-graded NLI."
        ),
        "avg_total_time_sec": round(float(df["total_time_sec"].mean()), 3),
        "median_total_time_sec": round(float(df["total_time_sec"].median()), 3),
        "avg_retrieval_time_sec": round(float(df["retrieval_time_sec"].mean()), 3),
        "avg_generation_time_sec": round(float(df["generation_time_sec"].mean()), 3),
        "avg_ram_mb": round(float(df["process_ram_mb"].mean()), 1),
        "peak_ram_mb": round(float(df["process_ram_mb"].max()), 1),
    }

    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = EVAL_RESULTS_DIR / f"{run_name}.csv"
    summary_path = EVAL_RESULTS_DIR / f"{run_name}_summary.json"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved detailed results: {csv_path}")
    print(f"Saved summary JSON:     {summary_path}")
    return df, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CampusDoc AI on a JSON question set.")
    parser.add_argument("--pdf", type=Path, required=True, help="Path to PDF document (40+ pages).")
    parser.add_argument("--questions", type=Path, required=True, help="Path to evaluation JSON.")
    parser.add_argument("--run-name", required=True, help="Name for this experiment run.")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieval-mode", choices=["vector", "hybrid"], default="hybrid")
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument("--no-gate", action="store_true", help="Disable relevance threshold gate.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--overwrite-index", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = RAGConfig(
        llm_model=args.llm_model,
        embed_model=args.embed_model,
        ollama_host=args.ollama_host,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        retrieval_mode=args.retrieval_mode,
        min_similarity=args.min_similarity,
        use_relevance_gate=not args.no_gate,
        temperature=args.temperature,
    )
    evaluate_run(
        pdf_path=args.pdf,
        questions_path=args.questions,
        run_name=args.run_name,
        config=config,
        overwrite_index=args.overwrite_index,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
