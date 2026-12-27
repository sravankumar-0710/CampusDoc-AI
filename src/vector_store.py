"""ChromaDB vector store with local Ollama embeddings and hybrid retrieval.

Design highlights:
- Uses Ollama's REST API directly via httpx (default: nomic-embed-text).
- Stores chunks persistently in ChromaDB under ./data/chroma_db using cosine space.
- Caches indexed PDFs by SHA-256 doc_id + chunking/embedding signature so
  re-loading the same document is instant.
- Supports both pure 'vector' retrieval and 'hybrid' (vector + BM25) retrieval
  for clean single-component A/B evaluation.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

from .bm25 import BM25Index
from .chunker import TextChunk
from .config import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_HOST

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """Raised when ChromaDB encounters a storage, permission, or corruption error."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with transparent similarity and fusion scores."""

    chunk_id: str
    page_number: int
    text: str
    vector_score: float  # Cosine similarity in [0, 1] (higher = closer)
    bm25_score: float  # Normalized BM25 score in [0, 1]
    combined_score: float  # Final ranking score used for ordering
    heading_hint: str = ""
    file_name: str = ""


class OllamaEmbeddingError(RuntimeError):
    """Raised when Ollama cannot produce embeddings."""


class OllamaEmbedder:
    """Minimal REST client for generating embeddings locally via Ollama."""

    def __init__(
        self,
        model: str = DEFAULT_EMBED_MODEL,
        host: str = DEFAULT_OLLAMA_HOST,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        """Embed a list of strings in batches using Ollama's /api/embed endpoint."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                try:
                    resp = client.post(
                        f"{self.host}/api/embed",
                        json={"model": self.model, "input": batch},
                    )
                    if resp.status_code == 404:
                        # Older Ollama versions expose /api/embeddings (single prompt)
                        batch_vecs = self._embed_legacy(client, batch)
                        vectors.extend(batch_vecs)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    batch_vecs = data.get("embeddings")
                    if not batch_vecs or len(batch_vecs) != len(batch):
                        raise OllamaEmbeddingError(
                            f"Unexpected embedding response from Ollama for model '{self.model}'."
                        )
                    vectors.extend(batch_vecs)
                except httpx.ConnectError as exc:
                    raise OllamaEmbeddingError(
                        f"Could not connect to Ollama at {self.host}. "
                        "Make sure Ollama is installed and running (`ollama serve`)."
                    ) from exc
                except httpx.HTTPStatusError as exc:
                    body = exc.response.text
                    raise OllamaEmbeddingError(
                        f"Ollama embedding error ({exc.response.status_code}) for model "
                        f"'{self.model}': {body}. Run: ollama pull {self.model}"
                    ) from exc

        return vectors

    def _embed_legacy(self, client: httpx.Client, batch: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in batch:
            resp = client.post(
                f"{self.host}/api/embeddings",
                json={"model": self.model, "prompt": text},
            )
            resp.raise_for_status()
            vec = resp.json().get("embedding")
            if not vec:
                raise OllamaEmbeddingError(
                    f"Legacy /api/embeddings returned no vector for model '{self.model}'."
                )
            vectors.append(vec)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user question."""
        return self.embed_texts([query], batch_size=1)[0]


def make_collection_name(doc_id: str, config_signature: str) -> str:
    """Create a valid ChromaDB collection name (3-63 chars, [a-zA-Z0-9_-])."""
    raw = f"campusdoc_{doc_id}_{config_signature}"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    return cleaned[:63].strip("_-")


def fuse_scores(
    vector_scores: list[float],
    bm25_scores: list[float],
    mode: str = "hybrid",
    vector_weight: float = 0.65,
    bm25_weight: float = 0.35,
) -> tuple[list[float], list[float]]:
    """Combine cosine similarity and raw BM25 scores transparently.

    Returns:
        (normalized_bm25_scores, combined_scores)
    """
    max_bm25 = max(bm25_scores) if bm25_scores else 0.0
    norm_bm25 = [s / max_bm25 if max_bm25 > 0 else 0.0 for s in bm25_scores]

    if mode == "vector":
        return norm_bm25, list(vector_scores)

    total_w = vector_weight + bm25_weight
    vw = vector_weight / total_w if total_w > 0 else 0.65
    bw = bm25_weight / total_w if total_w > 0 else 0.35

    combined = [
        vw * v_score + bw * b_score
        for v_score, b_score in zip(vector_scores, norm_bm25)
    ]
    return norm_bm25, combined


class CampusVectorStore:
    """Persistent ChromaDB wrapper with optional BM25 hybrid search."""

    def __init__(self, persist_dir: Path, embedder: OllamaEmbedder) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "ChromaDB is required for vector storage. Install it with: pip install chromadb"
            ) from exc

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._bm25_cache: dict[str, tuple[list[str], list[str], list[dict], BM25Index]] = {}

    def collection_exists(self, name: str) -> bool:
        try:
            existing = {c.name for c in self.client.list_collections()}
        except Exception as exc:
            logger.exception("Failed to list ChromaDB collections in %s", self.persist_dir)
            raise VectorStoreError(f"Could not read local vector store ({self.persist_dir}): {exc}") from exc
        if name not in existing:
            return False
        try:
            return self.client.get_collection(name).count() > 0
        except Exception as exc:
            logger.exception("Failed to inspect ChromaDB collection '%s'", name)
            raise VectorStoreError(f"Could not inspect collection '{name}': {exc}") from exc

    def get_collection_count(self, name: str) -> int:
        if not self.collection_exists(name):
            return 0
        return self.client.get_collection(name).count()

    def index_chunks(
        self,
        collection_name: str,
        chunks: list[TextChunk],
        doc_metadata: dict | None = None,
        overwrite: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> int:
        """Embed and store all chunks in ChromaDB. Returns total chunk count."""
        if not chunks:
            raise ValueError("Cannot index an empty list of chunks.")

        if self.collection_exists(collection_name) and not overwrite:
            return self.client.get_collection(collection_name).count()

        if overwrite:
            existing = {c.name for c in self.client.list_collections()}
            if collection_name in existing:
                try:
                    self.client.delete_collection(collection_name)
                except Exception as exc:
                    logger.exception("Failed to delete collection '%s' for overwrite", collection_name)
                    raise VectorStoreError(
                        f"Could not overwrite existing collection '{collection_name}': {exc}"
                    ) from exc
            self._bm25_cache.pop(collection_name, None)

        metadata = {"hnsw:space": "cosine"}
        if doc_metadata:
            metadata["doc_info"] = json.dumps(doc_metadata)

        collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata=metadata,
        )

        batch_size = 16
        total = len(chunks)
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            embeddings = self.embedder.embed_texts(texts, batch_size=batch_size)
            collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=texts,
                metadatas=[c.to_metadata() for c in batch],
                embeddings=embeddings,
            )
            if progress_callback:
                progress_callback(min(start + len(batch), total), total)

        # Invalidate BM25 cache so it rebuilds cleanly on next query
        self._bm25_cache.pop(collection_name, None)
        return collection.count()

    def _get_bm25_bundle(
        self, collection_name: str
    ) -> tuple[list[str], list[str], list[dict], BM25Index]:
        """Load all chunk texts from a collection once and cache its BM25 index."""
        cached = self._bm25_cache.get(collection_name)
        if cached is not None:
            return cached

        collection = self.client.get_collection(collection_name)
        all_rows = collection.get(include=["documents", "metadatas"])
        ids = all_rows["ids"]
        docs = all_rows["documents"]
        metas = all_rows["metadatas"]
        index = BM25Index(docs)
        bundle = (ids, docs, metas, index)
        self._bm25_cache[collection_name] = bundle
        return bundle

    def retrieve(
        self,
        collection_name: str,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        vector_weight: float = 0.65,
        bm25_weight: float = 0.35,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k most relevant chunks using vector or hybrid search."""
        collection = self.client.get_collection(collection_name)
        total_items = collection.count()
        if total_items == 0:
            return []

        query_vec = self.embedder.embed_query(query)

        if mode == "vector":
            n_results = min(top_k, total_items)
            results = collection.query(
                query_embeddings=[query_vec],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
            ids = results["ids"][0]
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0]
            retrieved: list[RetrievedChunk] = []
            for cid, doc, meta, dist in zip(ids, docs, metas, distances):
                # Chroma cosine distance = 1 - cosine_similarity
                sim = max(0.0, min(1.0, 1.0 - float(dist)))
                retrieved.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        page_number=int(meta.get("page_number", 0)),
                        text=doc,
                        vector_score=sim,
                        bm25_score=0.0,
                        combined_score=sim,
                        heading_hint=str(meta.get("heading_hint", "")),
                        file_name=str(meta.get("file_name", "")),
                    )
                )
            return retrieved

        # Hybrid mode: compute vector similarity over all chunks (or large pool) + BM25
        pool_size = min(total_items, max(top_k * 6, 40))
        vec_results = collection.query(
            query_embeddings=[query_vec],
            n_results=pool_size,
            include=["documents", "metadatas", "distances"],
        )
        vec_scores_by_id: dict[str, float] = {}
        for cid, dist in zip(vec_results["ids"][0], vec_results["distances"][0]):
            vec_scores_by_id[cid] = max(0.0, min(1.0, 1.0 - float(dist)))

        all_ids, all_docs, all_metas, bm25_index = self._get_bm25_bundle(collection_name)
        raw_bm25_scores = bm25_index.score_all(query)
        aligned_vec_scores = [vec_scores_by_id.get(cid, 0.0) for cid in all_ids]

        norm_bm25, combined = fuse_scores(
            vector_scores=aligned_vec_scores,
            bm25_scores=raw_bm25_scores,
            mode="hybrid",
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
        )

        ranked_indices = sorted(
            range(len(all_ids)), key=lambda i: combined[i], reverse=True
        )[:top_k]

        retrieved = []
        for i in ranked_indices:
            meta = all_metas[i]
            retrieved.append(
                RetrievedChunk(
                    chunk_id=all_ids[i],
                    page_number=int(meta.get("page_number", 0)),
                    text=all_docs[i],
                    vector_score=aligned_vec_scores[i],
                    bm25_score=norm_bm25[i],
                    combined_score=combined[i],
                    heading_hint=str(meta.get("heading_hint", "")),
                    file_name=str(meta.get("file_name", "")),
                )
            )
        return retrieved

    def sample_overview_chunks(
        self,
        collection_name: str,
        max_chunks: int = 8,
    ) -> list[RetrievedChunk]:
        """Select representative chunks spread evenly from start to end of a document.

        Used for broad summary/overview requests where similarity search against a
        phrase like "summarise the pdf" cannot represent the whole document.
        """
        all_ids, all_docs, all_metas, _ = self._get_bm25_bundle(collection_name)
        if not all_ids:
            return []

        ordered = sorted(
            range(len(all_ids)),
            key=lambda i: (int(all_metas[i].get("page_number", 0)), int(all_metas[i].get("chunk_index", 0))),
        )
        total = len(ordered)
        if total <= max_chunks:
            chosen = ordered
        else:
            # Always include the opening 2 chunks (title/intro/TOC), then sample evenly
            chosen = [ordered[0], ordered[1]]
            remaining_slots = max_chunks - 2
            rest = ordered[2:]
            if remaining_slots > 0 and rest:
                if remaining_slots == 1:
                    chosen.append(rest[len(rest) // 2])
                else:
                    step = (len(rest) - 1) / (remaining_slots - 1)
                    for k in range(remaining_slots):
                        idx = rest[round(k * step)]
                        if idx not in chosen:
                            chosen.append(idx)

        chunks: list[RetrievedChunk] = []
        for i in chosen:
            meta = all_metas[i]
            chunks.append(
                RetrievedChunk(
                    chunk_id=all_ids[i],
                    page_number=int(meta.get("page_number", 0)),
                    text=all_docs[i],
                    vector_score=0.0,
                    bm25_score=0.0,
                    combined_score=1.0,
                    heading_hint=str(meta.get("heading_hint", "")),
                    file_name=str(meta.get("file_name", "")),
                )
            )
        return chunks

    def find_code_chunks(
        self,
        collection_name: str,
        max_chunks: int | None = 8,
    ) -> tuple[list[RetrievedChunk], int, list[int]]:
        """Find chunks containing actual source code using language-agnostic code density.

        Vector/BM25 search for "all the code" matches prose mentioning the word "code"
        (like bibliographies) rather than real code blocks. Counting structural syntax
        tokens works across Python, Java, JS/TS, C/C++, and SQL.

        Returns:
            (selected_chunks, total_code_chunk_count, all_matching_pages)
        """
        import re as _re

        code_pattern = _re.compile(
            r"(\basync\s+def\s+\w+\s*\(|\bdef\s+\w+\s*\(|\bclass\s+\w+|\bimport\s+[\w.]+|"
            r"\bfrom\s+[\w.]+\s+import\b|\bfunction\s+\w*\s*\(|\bexport\s+(default\s+)?(function|class|const)\b|"
            r"\bpublic\s+(static\s+)?(class|void|int|String)\b|\bfunc\s+\w+\s*\(|\bfn\s+\w+\s*\(|"
            r"\bconst\s+\w+\s*=|\blet\s+\w+\s*=|#include\s*<|^\s*#!/|"
            r"\b(SELECT|INSERT\s+INTO|CREATE\s+TABLE|UPDATE)\b|"
            r"\breturn\b|=>|;\s*$|[{}\[\]])",
            _re.MULTILINE,
        )

        all_ids, all_docs, all_metas, _ = self._get_bm25_bundle(collection_name)
        scored: list[tuple[int, int, int, int]] = []  # (hits, -page, -chunk_idx, idx)
        for i, doc in enumerate(all_docs):
            hits = len(code_pattern.findall(doc))
            # Require at least 4 structural code markers so prose with "[1]" isn't counted
            if hits >= 4:
                meta = all_metas[i]
                page = int(meta.get("page_number", 0))
                cidx = int(meta.get("chunk_index", 0))
                scored.append((hits, -page, -cidx, i))

        if not scored:
            return [], 0, []

        all_pages = sorted({-p for _, p, _, _ in scored})
        total_found = len(scored)
        # Rank highest code density first, then present chosen snippets in document page order
        top_chosen = sorted(scored, reverse=True)
        if max_chunks is not None:
            top_chosen = top_chosen[:max_chunks]
        top_chosen.sort(key=lambda t: (-t[1], -t[2]))

        chunks: list[RetrievedChunk] = []
        for hits, _, _, i in top_chosen:
            meta = all_metas[i]
            chunks.append(
                RetrievedChunk(
                    chunk_id=all_ids[i],
                    page_number=int(meta.get("page_number", 0)),
                    text=all_docs[i],
                    vector_score=0.0,
                    bm25_score=0.0,
                    combined_score=round(min(1.0, hits / 20.0), 3),
                    heading_hint=str(meta.get("heading_hint", "")),
                    file_name=str(meta.get("file_name", "")),
                )
            )
        return chunks, total_found, all_pages

    def list_collections(self) -> list[dict]:
        """List persisted document collections with chunk counts and metadata."""
        try:
            collections = self.client.list_collections()
        except Exception as exc:
            logger.exception("Failed to list ChromaDB collections in %s", self.persist_dir)
            raise VectorStoreError(f"Could not list local collections: {exc}") from exc

        out: list[dict] = []
        for col in collections:
            info: dict = {"name": col.name, "count": col.count()}
            meta = col.metadata or {}
            if "doc_info" in meta:
                try:
                    info["doc_info"] = json.loads(meta["doc_info"])
                except json.JSONDecodeError as exc:
                    logger.warning("Corrupt doc_info metadata in collection '%s': %s", col.name, exc)
                    info["doc_info_error"] = str(exc)
            out.append(info)
        return out

    def delete_collection(self, name: str) -> None:
        try:
            self.client.delete_collection(name)
        except Exception as exc:
            logger.exception("Failed to delete ChromaDB collection '%s'", name)
            raise VectorStoreError(f"Could not delete collection '{name}': {exc}") from exc
        self._bm25_cache.pop(name, None)
