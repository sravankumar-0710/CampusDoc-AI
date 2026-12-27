"""PDF text extraction preserving exact 1-indexed page numbers.

Uses PyMuPDF (fitz) because it is fast, accurate on multi-column academic
layouts, and runs 100% locally with zero external API calls.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Union


@dataclass(frozen=True)
class PageContent:
    """Extracted and cleaned text for a single PDF page."""

    page_number: int  # 1-indexed, matching PDF viewers
    text: str
    char_count: int
    word_count: int
    is_mostly_empty: bool


@dataclass(frozen=True)
class ProcessedDocument:
    """Complete result of extracting a PDF document."""

    doc_id: str  # Short SHA-256 fingerprint of file bytes
    file_name: str
    total_pages: int
    non_empty_pages: int
    total_chars: int
    total_words: int
    likely_scanned: bool
    pages: list[PageContent]


def compute_doc_id(pdf_bytes: bytes) -> str:
    """Return a stable 12-char SHA-256 hex digest for deduplicating/caching PDFs."""
    return hashlib.sha256(pdf_bytes).hexdigest()[:12]


def clean_page_text(raw_text: str) -> str:
    """Clean common PDF extraction artifacts without altering factual content.

    - Normalizes CRLF/CR line endings
    - Fixes soft hyphens and line-break hyphenated words (e.g. 'curricu-\\nlum')
    - Collapses excessive horizontal spaces and blank lines
    """
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove invisible soft hyphens and zero-width characters
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    # Rejoin words split across lines with a hyphen (e.g., "examina-\ntion" -> "examination")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Collapse repeated spaces/tabs on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive newlines down to a paragraph break
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf(source: Union[str, Path, bytes], file_name: str | None = None) -> ProcessedDocument:
    """Extract cleaned text page-by-page from a PDF path or raw bytes.

    Args:
        source: File path to a PDF or raw PDF bytes (e.g. from Streamlit uploader).
        file_name: Optional display filename when passing raw bytes.

    Returns:
        ProcessedDocument containing per-page text and document statistics.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        pdf_bytes = path.read_bytes()
        resolved_name = file_name or path.name
    elif isinstance(source, (bytes, bytearray)):
        pdf_bytes = bytes(source)
        resolved_name = file_name or "uploaded_document.pdf"
    else:
        raise TypeError(f"Unsupported PDF source type: {type(source).__name__}")

    if not pdf_bytes:
        raise ValueError("The provided PDF file is empty (0 bytes).")

    doc_id = compute_doc_id(pdf_bytes)
    pages: list[PageContent] = []

    try:
        import pymupdf
    except ImportError as exc:
        raise ImportError(
            "PyMuPDF is required for PDF extraction. Install it with: pip install pymupdf"
        ) from exc

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        total_pages = len(pdf)
        if total_pages == 0:
            raise ValueError("The PDF contains 0 pages.")

        for idx, page in enumerate(pdf, start=1):
            # "text" preserves reading order using PyMuPDF's layout heuristics
            raw_text = page.get_text("text")
            cleaned = clean_page_text(raw_text)
            char_count = len(cleaned)
            word_count = len(cleaned.split()) if cleaned else 0
            pages.append(
                PageContent(
                    page_number=idx,
                    text=cleaned,
                    char_count=char_count,
                    word_count=word_count,
                    is_mostly_empty=(char_count < 30),
                )
            )

    non_empty_pages = sum(1 for p in pages if not p.is_mostly_empty)
    total_chars = sum(p.char_count for p in pages)
    total_words = sum(p.word_count for p in pages)
    # Heuristic: if >70% of pages have almost no extractable text, it's probably scanned
    likely_scanned = (non_empty_pages / total_pages) < 0.30

    return ProcessedDocument(
        doc_id=doc_id,
        file_name=resolved_name,
        total_pages=total_pages,
        non_empty_pages=non_empty_pages,
        total_chars=total_chars,
        total_words=total_words,
        likely_scanned=likely_scanned,
        pages=pages,
    )
