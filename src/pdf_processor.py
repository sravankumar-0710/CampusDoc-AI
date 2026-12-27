"""PDF text extraction preserving exact 1-indexed page numbers.

Uses PyMuPDF (fitz) because it is fast, accurate on multi-column academic
layouts, and runs 100% locally with zero external API calls.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)


def find_tesseract_binary() -> str | None:
    """Locate the local Tesseract OCR executable, if installed."""
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ):
        if Path(candidate).exists():
            return candidate
    return None


def is_tesseract_available() -> bool:
    """Return True if local Tesseract OCR is installed and accessible."""
    return find_tesseract_binary() is not None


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
    ocr_pages: list[int] = field(default_factory=list)
    ocr_warning: str = ""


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


def _ocr_page_with_pymupdf(page, language: str = "eng", dpi: int = 200) -> str:
    """Run local Tesseract OCR on a single PyMuPDF page."""
    tess_bin = find_tesseract_binary()
    if tess_bin:
        # Help PyMuPDF locate tessdata on Windows when not in PATH
        tess_dir = str(Path(tess_bin).parent)
        if tess_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{tess_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        tessdata_dir = Path(tess_bin).parent / "tessdata"
        if tessdata_dir.exists() and not os.environ.get("TESSDATA_PREFIX"):
            os.environ["TESSDATA_PREFIX"] = str(tessdata_dir)
    tp = page.get_textpage_ocr(language=language, dpi=dpi, full=True)
    return page.get_text("text", textpage=tp)


def extract_pdf(
    source: Union[str, Path, bytes],
    file_name: str | None = None,
    enable_ocr: bool = True,
    ocr_language: str = "eng",
) -> ProcessedDocument:
    """Extract cleaned text page-by-page from a PDF path or raw bytes.

    For mostly-empty (likely scanned) pages, automatically runs local OCR via
    PyMuPDF + Tesseract when `enable_ocr=True` and Tesseract is installed.

    Args:
        source: File path to a PDF or raw PDF bytes (e.g. from Streamlit uploader).
        file_name: Optional display filename when passing raw bytes.
        enable_ocr: Attempt local OCR on scanned/image-only pages.
        ocr_language: Tesseract language code (default: "eng").

    Returns:
        ProcessedDocument containing per-page text, OCR metadata, and statistics.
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
    ocr_pages: list[int] = []
    ocr_warning = ""
    tess_ready = enable_ocr and is_tesseract_available()
    saw_empty_page = False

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

            if len(cleaned) < 30:
                saw_empty_page = True
                if tess_ready:
                    try:
                        ocr_raw = _ocr_page_with_pymupdf(page, language=ocr_language)
                        ocr_cleaned = clean_page_text(ocr_raw)
                        if len(ocr_cleaned) > len(cleaned):
                            cleaned = ocr_cleaned
                            ocr_pages.append(idx)
                    except Exception as exc:
                        logger.warning("OCR failed on page %d of %s: %s", idx, resolved_name, exc)
                        if not ocr_warning:
                            ocr_warning = f"OCR failed on page {idx}: {exc}"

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
    # Heuristic: if >70% of pages still have almost no extractable text, it's probably scanned
    likely_scanned = (non_empty_pages / total_pages) < 0.30

    if saw_empty_page and likely_scanned and enable_ocr and not tess_ready:
        ocr_warning = (
            "Scanned pages detected, but Tesseract OCR is not installed locally. "
            "Install it (`winget install --id UB-Mannheim.TesseractOCR -e`, "
            "`sudo apt install tesseract-ocr`, or `brew install tesseract`) "
            "to enable automatic local OCR."
        )

    return ProcessedDocument(
        doc_id=doc_id,
        file_name=resolved_name,
        total_pages=total_pages,
        non_empty_pages=non_empty_pages,
        total_chars=total_chars,
        total_words=total_words,
        likely_scanned=likely_scanned,
        pages=pages,
        ocr_pages=ocr_pages,
        ocr_warning=ocr_warning,
    )
