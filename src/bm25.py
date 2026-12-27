"""Lightweight pure-Python Okapi BM25 keyword retriever.

Why include BM25 alongside ChromaDB vector search?
Vector embeddings capture meaning ("credit hours" <-> "course weight"), while
BM25 excels at exact identifiers like course codes ("CS301"), semester numbers,
regulation clauses ("Rule 4.2"), and rare academic terms. Combining both gives
stronger retrieval on university PDFs with zero extra dependencies.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small stopword list to keep keyword scoring focused on informative terms
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "by", "can", "could",
        "do", "doc", "document", "does", "file", "find", "for", "from", "give",
        "has", "have", "if", "in", "inside", "is", "it", "its", "me", "of",
        "on", "or", "pdf", "please", "present", "show", "tell", "that", "the",
        "this", "to", "was", "were", "what", "when", "where", "which", "who",
        "will", "with", "would", "you", "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that filters common English stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1 or t.isdigit()]


class BM25Index:
    """In-memory Okapi BM25 index over document chunks."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count = len(documents)
        self.doc_lengths: list[int] = []
        self.term_freqs: list[Counter[str]] = []
        self.doc_freqs: Counter[str] = Counter()

        for doc in documents:
            tokens = tokenize(doc)
            self.doc_lengths.append(len(tokens))
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            for term in tf:
                self.doc_freqs[term] += 1

        self.avg_doc_length = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count > 0 else 0.0
        )

    def _idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        if df == 0 or self.doc_count == 0:
            return 0.0
        return math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))

    def score_all(self, query: str) -> list[float]:
        """Return BM25 relevance score for every indexed document."""
        if self.doc_count == 0 or self.avg_doc_length == 0.0:
            return [0.0] * self.doc_count

        query_terms = tokenize(query)
        if not query_terms:
            return [0.0] * self.doc_count

        scores = [0.0] * self.doc_count
        idfs = {term: self._idf(term) for term in set(query_terms)}

        for idx in range(self.doc_count):
            tf_map = self.term_freqs[idx]
            doc_len = self.doc_lengths[idx]
            length_norm = 1.0 - self.b + self.b * (doc_len / self.avg_doc_length)
            score = 0.0
            for term in query_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * length_norm
                score += idfs[term] * (tf * (self.k1 + 1.0)) / denom
            scores[idx] = score

        return scores
