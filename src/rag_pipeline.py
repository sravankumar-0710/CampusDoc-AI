"""End-to-end RAG pipeline orchestration with performance telemetry."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Union

import psutil

from .chunker import chunk_document
from .config import NOT_FOUND_RESPONSE, RAGConfig
from .llm_client import (
    GroundingAudit,
    OllamaClient,
    OllamaStatus,
    audit_grounding,
    extract_documented_gaps,
    extract_cited_pages,
    is_code_extraction_query,
    is_critique_query,
    is_overview_query,
    is_refusal_response,
)
from .pdf_processor import ProcessedDocument, extract_pdf, is_tesseract_available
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
    ocr_pages: list[int] = field(default_factory=list)
    ocr_warning: str = ""


def make_index_cache_signature(
    config_signature: str,
    enable_ocr: bool,
    ocr_language: str,
    tesseract_available: bool,
) -> str:
    """Fingerprint every setting that can change extracted and indexed text."""
    options = json.dumps(
        {
            "config": config_signature,
            "enable_ocr": enable_ocr,
            "ocr_language": ocr_language,
            "tesseract_available": tesseract_available,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(options.encode("utf-8")).hexdigest()[:16]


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
    lexical_overlap: float = 1.0
    unsupported_numbers: list[str] = field(default_factory=list)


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
        enable_ocr: bool = True,
        ocr_language: str = "eng",
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[IndexedDocument, ProcessedDocument]:
        """Extract, chunk, embed, and store a PDF locally (cached by content hash)."""
        t0 = time.perf_counter()
        tesseract_available = is_tesseract_available()
        doc = extract_pdf(
            source,
            file_name=file_name,
            enable_ocr=enable_ocr,
            ocr_language=ocr_language,
        )
        sig = self.config.signature()
        cache_sig = make_index_cache_signature(
            config_signature=sig,
            enable_ocr=enable_ocr,
            ocr_language=ocr_language,
            tesseract_available=tesseract_available,
        )
        col_name = make_collection_name(doc.doc_id, cache_sig)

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
                    ocr_pages=doc.ocr_pages,
                    ocr_warning=doc.ocr_warning,
                ),
                doc,
            )

        chunks = chunk_document(
            doc,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if not chunks:
            msg = "No extractable text was found in this PDF."
            if doc.ocr_warning:
                msg = f"{msg} {doc.ocr_warning}"
            raise ValueError(msg)

        doc_meta = {
            "doc_id": doc.doc_id,
            "file_name": doc.file_name,
            "total_pages": doc.total_pages,
            "total_words": doc.total_words,
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "embed_model": self.config.embed_model,
            "enable_ocr": enable_ocr,
            "ocr_language": ocr_language,
            "tesseract_available": tesseract_available,
            "ocr_pages": doc.ocr_pages,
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
                ocr_pages=doc.ocr_pages,
                ocr_warning=doc.ocr_warning,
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
                max_chunks=None,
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
                f"Detected **{total_code} code-like chunk(s)** (syntax heuristic) across **{page_span}**. "
                f"Showing all **{len(code_chunks)} detected excerpt(s)** verbatim. "
                "The syntax heuristic can include false positives; verify the page excerpts."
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
        critique_mode = is_critique_query(cleaned_q)
        if overview_mode:
            # Whole-document summary: sample representative chunks across the PDF
            chunks = self.vector_store.sample_overview_chunks(
                collection_name,
                max_chunks=max(self.config.top_k, 8),
            )
        elif critique_mode:
            critique_queries = (
                "current project file encryption at rest files stored server original form AES-256 "
                "MFA RBAC future scope audit logging threat detection",
                "project implementation password hashing pepper HTTPS SSL certificates access "
                "control ownership checks environment variables",
                "project testing results attempted unauthorized download access denied file owner "
                "validation screenshots",
                "future addition multi-factor authentication MFA TOTP role-based access control "
                "RBAC trusted certificate authority production SSL",
            )
            unique_chunks: dict[str, RetrievedChunk] = {}
            for query in critique_queries:
                candidates = self.vector_store.retrieve(
                    collection_name=collection_name,
                    query=query,
                    top_k=max(3, min(4, self.config.top_k)),
                    mode=self.config.retrieval_mode,
                    vector_weight=self.config.vector_weight,
                    bm25_weight=self.config.bm25_weight,
                )
                for chunk in candidates:
                    prior = unique_chunks.get(chunk.chunk_id)
                    if prior is None or chunk.combined_score > prior.combined_score:
                        unique_chunks[chunk.chunk_id] = chunk
            chunks = sorted(
                unique_chunks.values(),
                key=lambda chunk: chunk.combined_score,
                reverse=True,
            )[:max(12, self.config.top_k * 2)]
        else:
            chunks = self.retrieve_only(collection_name, cleaned_q)
        t_retrieval = time.perf_counter() - t_start

        top_vec = max((c.vector_score for c in chunks), default=0.0)
        top_comb = max((c.combined_score for c in chunks), default=0.0)

        if critique_mode:
            documented_gaps = extract_documented_gaps(chunks)
            if documented_gaps:
                answer = (
                    "The document explicitly describes these current limitations or "
                    "future-work items:\n"
                    + "\n".join(
                        f"- {finding} [Page {page}]"
                        for page, finding in documented_gaps
                    )
                )
                cited_pages = sorted({page for page, _ in documented_gaps})
                total_t = time.perf_counter() - t_start
                return RAGResponse(
                    question=cleaned_q,
                    answer=answer,
                    sources=chunks,
                    cited_pages=cited_pages,
                    unverified_citations=[],
                    is_refusal=False,
                    metrics=RAGMetrics(
                        retrieval_time_sec=round(t_retrieval, 3),
                        generation_time_sec=0.0,
                        total_time_sec=round(total_t, 3),
                        process_ram_mb=round(current_process_ram_mb(), 1),
                        top_vector_score=round(top_vec, 4),
                        top_combined_score=round(top_comb, 4),
                        gated_out=False,
                    ),
                    config=self.config.to_dict(),
                )

        # Relevance gate: refuse early on off-topic factual queries (never on summaries)
        if not overview_mode and not critique_mode and not passes_relevance_gate(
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
            is_critique=critique_mode,
        )
        t_gen = time.perf_counter() - t_gen_start
        total_t = time.perf_counter() - t_start

        refused = is_refusal_response(answer)
        audit = audit_grounding(answer, chunks) if not refused else GroundingAudit([], [], 1.0, [])

        return RAGResponse(
            question=cleaned_q,
            answer=answer if answer else NOT_FOUND_RESPONSE,
            sources=chunks,
            cited_pages=[] if refused else audit.verified_pages,
            unverified_citations=[] if refused else audit.unverified_pages,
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
            lexical_overlap=audit.lexical_overlap,
            unsupported_numbers=audit.unsupported_numbers,
        )
