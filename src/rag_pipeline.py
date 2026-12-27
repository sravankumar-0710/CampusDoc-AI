"""End-to-end RAG pipeline orchestration with performance telemetry."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Union

import psutil

from .chunker import chunk_document
from .config import NOT_FOUND_RESPONSE, RAGConfig
from .llm_client import (
    OllamaClient,
    OllamaStatus,
    extract_cited_pages,
    is_code_extraction_query,
    is_overview_query,
    is_refusal_response,
)
from .pdf_processor import ProcessedDocument, extract_pdf
from .vector_store import (
    CampusVectorStore,
    OllamaEmbedder,
    RetrievedChunk,
    make_collection_name,
)


@dataclass(frozen=True)
class IndexedDocument:
    """Metadata describing an indexed PDF collection ready for Q&A."""

    doc_id: str
    file_name: str
    collection_name: str
    total_pages: int
    non_empty_pages: int
    total_words: int
    chunk_count: int
    likely_scanned: bool
    from_cache: bool
    index_time_sec: float
    config_signature: str


@dataclass(frozen=True)
class RAGMetrics:
    """Latency and memory metrics recorded per query."""

    retrieval_time_sec: float
    generation_time_sec: float
    total_time_sec: float
    process_ram_mb: float
    top_vector_score: float
    top_combined_score: float
    gated_out: bool


@dataclass(frozen=True)
class RAGResponse:
    """Complete grounded response returned by CampusDoc AI."""

    question: str
    answer: str
    sources: list[RetrievedChunk]
    cited_pages: list[int]
    unverified_citations: list[int]
    is_refusal: bool
    metrics: RAGMetrics
    config: dict = field(default_factory=dict)


def current_process_ram_mb() -> float:
    """Return current Python process RSS memory usage in megabytes."""
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024 * 1024)


def passes_relevance_gate(
    chunks: list[RetrievedChunk],
    min_similarity: float,
    use_gate: bool,
) -> bool:
    """Return True if at least one retrieved passage is semantically relevant."""
    if not chunks:
        return False
    if not use_gate:
        return True
    best_vec_sim = max(c.vector_score for c in chunks)
    return best_vec_sim >= min_similarity


class CampusRAGPipeline:
    """Coordinates PDF extraction, chunking, indexing, retrieval, and generation."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.embedder = OllamaEmbedder(
            model=self.config.embed_model,
            host=self.config.ollama_host,
        )
        self.vector_store = CampusVectorStore(
            persist_dir=self.config.chroma_dir,
            embedder=self.embedder,
        )
        self.llm = OllamaClient(
            model=self.config.llm_model,
            host=self.config.ollama_host,
        )

    def check_ollama(self) -> OllamaStatus:
        """Check local Ollama availability and installed models."""
        return self.llm.health_check()

    def index_pdf(
        self,
        source: Union[str, Path, bytes],
        file_name: str | None = None,
        overwrite: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[IndexedDocument, ProcessedDocument]:
        """Extract, chunk, embed, and store a PDF locally (cached by content hash)."""
        t0 = time.perf_counter()
        doc = extract_pdf(source, file_name=file_name)
        sig = self.config.signature()
        col_name = make_collection_name(doc.doc_id, sig)

        if not overwrite and self.vector_store.collection_exists(col_name):
            chunk_count = self.vector_store.get_collection_count(col_name)
            return (
                IndexedDocument(
                    doc_id=doc.doc_id,
                    file_name=doc.file_name,
                    collection_name=col_name,
                    total_pages=doc.total_pages,
                    non_empty_pages=doc.non_empty_pages,
                    total_words=doc.total_words,
                    chunk_count=chunk_count,
                    likely_scanned=doc.likely_scanned,
                    from_cache=True,
                    index_time_sec=round(time.perf_counter() - t0, 3),
                    config_signature=sig,
                ),
                doc,
            )

        chunks = chunk_document(
            doc,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if not chunks:
            raise ValueError(
                "No extractable text was found in this PDF. "
                "If it is a scanned image PDF, OCR is required first."
            )

        doc_meta = {
            "doc_id": doc.doc_id,
            "file_name": doc.file_name,
            "total_pages": doc.total_pages,
            "total_words": doc.total_words,
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "embed_model": self.config.embed_model,
        }

        chunk_count = self.vector_store.index_chunks(
            collection_name=col_name,
            chunks=chunks,
            doc_metadata=doc_meta,
            overwrite=overwrite,
            progress_callback=progress_callback,
        )

        return (
            IndexedDocument(
                doc_id=doc.doc_id,
                file_name=doc.file_name,
                collection_name=col_name,
                total_pages=doc.total_pages,
                non_empty_pages=doc.non_empty_pages,
                total_words=doc.total_words,
                chunk_count=chunk_count,
                likely_scanned=doc.likely_scanned,
                from_cache=False,
                index_time_sec=round(time.perf_counter() - t0, 3),
                config_signature=sig,
            ),
            doc,
        )

    def retrieve_only(self, collection_name: str, question: str) -> list[RetrievedChunk]:
        """Run retrieval without calling the LLM (useful for debugging and eval)."""
        return self.vector_store.retrieve(
            collection_name=collection_name,
            query=question,
            top_k=self.config.top_k,
            mode=self.config.retrieval_mode,
            vector_weight=self.config.vector_weight,
            bm25_weight=self.config.bm25_weight,
        )

    def ask(self, collection_name: str, question: str) -> RAGResponse:
        """Answer a question strictly from the indexed document with citations."""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty.")

        t_start = time.perf_counter()

        # Broad whole-PDF code extraction uses code-density detection instead of prose search
        if is_code_extraction_query(cleaned_q):
            code_chunks, total_code, code_pages = self.vector_store.find_code_chunks(
                collection_name,
                max_chunks=max(self.config.top_k, 8),
            )
            t_ret = time.perf_counter() - t_start
            if not code_chunks:
                return RAGResponse(
                    question=cleaned_q,
                    answer=NOT_FOUND_RESPONSE,
                    sources=[],
                    cited_pages=[],
                    unverified_citations=[],
                    is_refusal=True,
                    metrics=RAGMetrics(
                        retrieval_time_sec=round(t_ret, 3),
                        generation_time_sec=0.0,
                        total_time_sec=round(t_ret, 3),
                        process_ram_mb=round(current_process_ram_mb(), 1),
                        top_vector_score=0.0,
                        top_combined_score=0.0,
                        gated_out=False,
                    ),
                    config=self.config.to_dict(),
                )

            page_span = (
                f"pages {code_pages[0]}–{code_pages[-1]}"
                if len(code_pages) > 1
                else f"page {code_pages[0]}"
            )
            lines = [
                f"Found **{total_code} code sections** across **{page_span}**. "
                f"Because small local models cannot fit every page of code into one reply, "
                f"here are the **{len(code_chunks)} densest code excerpts** verbatim "
                "(ask about a specific function, class, or topic to pull others):"
            ]
            cited = sorted({c.page_number for c in code_chunks})
            for chunk in code_chunks:
                lines.append(f"\n**[Page {chunk.page_number}]**\n```\n{chunk.text.strip()}\n```")
            return RAGResponse(
                question=cleaned_q,
                answer="\n".join(lines),
                sources=code_chunks,
                cited_pages=cited,
                unverified_citations=[],
                is_refusal=False,
                metrics=RAGMetrics(
                    retrieval_time_sec=round(t_ret, 3),
                    generation_time_sec=0.0,
                    total_time_sec=round(t_ret, 3),
                    process_ram_mb=round(current_process_ram_mb(), 1),
                    top_vector_score=0.0,
                    top_combined_score=max(c.combined_score for c in code_chunks),
                    gated_out=False,
                ),
                config=self.config.to_dict(),
            )

        overview_mode = is_overview_query(cleaned_q)
        if overview_mode:
            # Whole-document summary: sample representative chunks across the PDF
            chunks = self.vector_store.sample_overview_chunks(
                collection_name,
                max_chunks=max(self.config.top_k, 8),
            )
        else:
            chunks = self.retrieve_only(collection_name, cleaned_q)
        t_retrieval = time.perf_counter() - t_start

        top_vec = max((c.vector_score for c in chunks), default=0.0)
        top_comb = max((c.combined_score for c in chunks), default=0.0)

        # Relevance gate: refuse early on off-topic factual queries (never on summaries)
        if not overview_mode and not passes_relevance_gate(
            chunks,
            min_similarity=self.config.min_similarity,
            use_gate=self.config.use_relevance_gate,
        ):
            total_t = time.perf_counter() - t_start
            return RAGResponse(
                question=cleaned_q,
                answer=NOT_FOUND_RESPONSE,
                sources=chunks,
                cited_pages=[],
                unverified_citations=[],
                is_refusal=True,
                metrics=RAGMetrics(
                    retrieval_time_sec=round(t_retrieval, 3),
                    generation_time_sec=0.0,
                    total_time_sec=round(total_t, 3),
                    process_ram_mb=round(current_process_ram_mb(), 1),
                    top_vector_score=round(top_vec, 4),
                    top_combined_score=round(top_comb, 4),
                    gated_out=True,
                ),
                config=self.config.to_dict(),
            )

        t_gen_start = time.perf_counter()
        answer = self.llm.generate(
            question=cleaned_q,
            chunks=chunks,
            temperature=self.config.temperature,
            max_tokens=max(self.config.max_tokens, 900) if overview_mode else self.config.max_tokens,
            num_ctx=self.config.num_ctx,
            is_overview=overview_mode,
        )
        t_gen = time.perf_counter() - t_gen_start
        total_t = time.perf_counter() - t_start

        refused = is_refusal_response(answer)
        retrieved_pages = {c.page_number for c in chunks}
        all_cited = extract_cited_pages(answer)
        verified_cited = [p for p in all_cited if p in retrieved_pages]
        unverified = [p for p in all_cited if p not in retrieved_pages]

        return RAGResponse(
            question=cleaned_q,
            answer=answer if answer else NOT_FOUND_RESPONSE,
            sources=chunks,
            cited_pages=[] if refused else verified_cited,
            unverified_citations=[] if refused else unverified,
            is_refusal=refused,
            metrics=RAGMetrics(
                retrieval_time_sec=round(t_retrieval, 3),
                generation_time_sec=round(t_gen, 3),
                total_time_sec=round(total_t, 3),
                process_ram_mb=round(current_process_ram_mb(), 1),
                top_vector_score=round(top_vec, 4),
                top_combined_score=round(top_comb, 4),
                gated_out=False,
            ),
            config=self.config.to_dict(),
        )
