"""Central configuration for CampusDoc AI.

Every tunable knob lives here so both the Streamlit UI and the
evaluation scripts share the exact same defaults and can override
single parameters cleanly for A/B experiments.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"
EVAL_DIR = BASE_DIR / "eval"
EVAL_RESULTS_DIR = EVAL_DIR / "results"

# Default local Ollama models (LLM is strictly < 4B parameters)
DEFAULT_LLM_MODEL = os.getenv("CAMPUSDOC_LLM_MODEL", "qwen2.5:3b")
DEFAULT_EMBED_MODEL = os.getenv("CAMPUSDOC_EMBED_MODEL", "nomic-embed-text")
DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

# Single source of truth for the default relevance threshold (cosine similarity).
# Heuristic tuned for nomic-embed-text; calibrate per document/model when evaluating.
DEFAULT_MIN_SIMILARITY = 0.50

# Version tag included in vector cache signatures; bump if chunking logic changes
CHUNKER_VERSION = "v1"

# Exact refusal phrase required when the document lacks the answer
NOT_FOUND_RESPONSE = "I couldn't find this information in the uploaded document."


@dataclass(frozen=True)
class RAGConfig:
    """Immutable configuration snapshot for indexing, retrieval, and generation."""

    # Models
    llm_model: str = DEFAULT_LLM_MODEL
    embed_model: str = DEFAULT_EMBED_MODEL
    ollama_host: str = DEFAULT_OLLAMA_HOST

    # Chunking
    chunk_size: int = 800  # characters
    chunk_overlap: int = 150  # characters

    # Retrieval
    top_k: int = 5
    retrieval_mode: str = "hybrid"  # "vector" | "hybrid"
    vector_weight: float = 0.65  # used in hybrid mode
    bm25_weight: float = 0.35  # used in hybrid mode
    min_similarity: float = DEFAULT_MIN_SIMILARITY  # shared default from config.py
    use_relevance_gate: bool = True

    # Generation
    temperature: float = 0.1  # low temperature minimizes hallucination
    max_tokens: int = 512
    num_ctx: int = 4096

    # Storage paths
    chroma_dir: Path = field(default_factory=lambda: CHROMA_DIR)

    def signature(self) -> str:
        """Cache key identifying embedding + chunking settings ONLY.

        `llm_model`, `ollama_host`, `retrieval_mode`, `top_k`, and `temperature`
        are intentionally excluded so switching chat models or tuning retrieval
        reuses the existing ChromaDB vectors without expensive re-embedding.
        Bump `CHUNKER_VERSION` whenever chunking logic itself changes.
        """
        safe_embed = self.embed_model.replace(":", "_").replace("/", "_")
        return f"{CHUNKER_VERSION}_cs{self.chunk_size}_co{self.chunk_overlap}_{safe_embed}"

    def to_dict(self) -> dict:
        return {
            "llm_model": self.llm_model,
            "embed_model": self.embed_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "retrieval_mode": self.retrieval_mode,
            "vector_weight": self.vector_weight,
            "bm25_weight": self.bm25_weight,
            "min_similarity": self.min_similarity,
            "use_relevance_gate": self.use_relevance_gate,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "num_ctx": self.num_ctx,
        }


def ensure_directories() -> None:
    """Create local runtime directories if they don't already exist."""
    for directory in (DATA_DIR, CHROMA_DIR, UPLOAD_DIR, SAMPLE_DOCS_DIR, EVAL_RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
