"""Page-preserving recursive text chunker.

Splits each page independently so every chunk maps unambiguously to one
exact page number. Paragraphs and sentences are kept intact whenever
possible so the retriever and LLM see coherent passages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .pdf_processor import PageContent, ProcessedDocument


@dataclass(frozen=True)
class TextChunk:
    """A single searchable chunk of text linked to its exact PDF page."""

    chunk_id: str
    doc_id: str
    file_name: str
    page_number: int  # 1-indexed
    chunk_index: int  # 0-indexed within document
    text: str
    char_count: int
    heading_hint: str = ""

    def to_metadata(self) -> dict[str, str | int]:
        """Flat metadata dictionary compatible with ChromaDB."""
        return {
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "char_count": self.char_count,
            "heading_hint": self.heading_hint,
        }


def _detect_heading_hint(page_text: str) -> str:
    """Best-effort short heading guess from the first non-empty line of a page."""
    for line in page_text.splitlines():
        stripped = line.strip()
        if 3 <= len(stripped) <= 90 and not stripped.endswith("."):
            return stripped
    return ""


def _split_long_unit(text: str, max_size: int) -> list[str]:
    """Split a piece of text longer than max_size on sentence, then word boundaries."""
    if len(text) <= max_size:
        return [text]

    # Try splitting by sentence boundaries first
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1:
        parts: list[str] = []
        current = ""
        for sent in sentences:
            if not current:
                current = sent
            elif len(current) + 1 + len(sent) <= max_size:
                current = f"{current} {sent}"
            else:
                parts.append(current)
                current = sent
        if current:
            parts.append(current)
        # Recursively handle any single sentence still exceeding max_size
        final: list[str] = []
        for part in parts:
            if len(part) > max_size:
                final.extend(_split_by_words(part, max_size))
            else:
                final.append(part)
        return final

    return _split_by_words(text, max_size)


def _split_by_words(text: str, max_size: int) -> list[str]:
    """Last-resort word-boundary split so no chunk exceeds max_size arbitrarily."""
    words = text.split()
    parts: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_size:
            current = f"{current} {word}"
        else:
            parts.append(current)
            current = word
    if current:
        parts.append(current)
    return parts


def _overlap_tail(text: str, overlap: int) -> str:
    """Grab up to `overlap` trailing characters without cutting mid-word."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    # Advance to the first space so we start on a clean word boundary
    first_space = tail.find(" ")
    if first_space != -1 and first_space < len(tail) - 1:
        return tail[first_space + 1 :].strip()
    return tail.strip()


def chunk_page(
    page: PageContent,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split a single page's cleaned text into overlapping coherent chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    text = page.text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Step 1: Break into paragraphs (or lines if no blank lines exist)
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for para in raw_paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            # Try line breaks before falling back to sentence splitting
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            if len(lines) > 1:
                for line in lines:
                    units.extend(_split_long_unit(line, chunk_size))
            else:
                units.extend(_split_long_unit(para, chunk_size))

    # Step 2: Pack units into chunks with overlapping trailing context
    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 2 + len(unit) <= chunk_size:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current.strip())
            overlap_text = _overlap_tail(current, chunk_overlap)
            if overlap_text and len(overlap_text) + 2 + len(unit) <= chunk_size:
                current = f"{overlap_text}\n\n{unit}"
            else:
                current = unit

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_document(
    document: ProcessedDocument,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk every non-empty page of a ProcessedDocument while keeping page numbers."""
    all_chunks: list[TextChunk] = []
    global_idx = 0

    for page in document.pages:
        if not page.text.strip():
            continue
        heading_hint = _detect_heading_hint(page.text)
        page_texts = chunk_page(page, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for local_idx, text in enumerate(page_texts):
            chunk_id = f"{document.doc_id}_p{page.page_number}_c{local_idx}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    file_name=document.file_name,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    text=text,
                    char_count=len(text),
                    heading_hint=heading_hint,
                )
            )
            global_idx += 1

    return all_chunks
