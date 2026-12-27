"""Unit tests for CampusDoc AI components that run without Ollama/network."""

from __future__ import annotations

import unittest

from src.bm25 import BM25Index, tokenize
from src.chunker import chunk_document, chunk_page
from src.config import CHUNKER_VERSION, DEFAULT_MIN_SIMILARITY, NOT_FOUND_RESPONSE, RAGConfig
from src.llm_client import (
    OVERVIEW_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    audit_grounding,
    build_user_prompt,
    estimate_param_warning,
    extract_documented_gaps,
    extract_cited_pages,
    is_code_extraction_query,
    is_critique_query,
    is_overview_query,
    is_refusal_response,
)
from src.pdf_processor import PageContent, ProcessedDocument, clean_page_text, compute_doc_id
from src.rag_pipeline import make_index_cache_signature, passes_relevance_gate
from src.vector_store import RetrievedChunk, fuse_scores, make_collection_name


class TestPDFCleaning(unittest.TestCase):
    def test_rejoins_hyphenated_line_breaks_and_normalizes_space(self):
        raw = "The examina-\ntion   policy\u00ad requires\r\n\r\n\r\n75% attendance."
        cleaned = clean_page_text(raw)
        self.assertEqual(cleaned, "The examination policy requires\n\n75% attendance.")

    def test_compute_doc_id_is_deterministic_12_chars(self):
        a = compute_doc_id(b"hello world")
        b = compute_doc_id(b"hello world")
        c = compute_doc_id(b"hello world!")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 12)

    def test_scanned_pdf_surfaces_ocr_warning_when_tesseract_missing(self):
        from unittest.mock import patch
        import pymupdf
        from src.pdf_processor import extract_pdf

        pdf = pymupdf.open()
        pdf.new_page()  # blank / image-only style page
        pdf_bytes = pdf.tobytes()
        pdf.close()

        with patch("src.pdf_processor.is_tesseract_available", return_value=False):
            doc = extract_pdf(pdf_bytes, file_name="scan.pdf", enable_ocr=True)
        self.assertTrue(doc.likely_scanned)
        self.assertIn("Tesseract OCR", doc.ocr_warning)

    def test_scanned_pdf_uses_ocr_text_when_available(self):
        from unittest.mock import patch
        import pymupdf
        from src.pdf_processor import extract_pdf

        pdf = pymupdf.open()
        pdf.new_page()
        pdf_bytes = pdf.tobytes()
        pdf.close()
        recognized = "OCR recovered enough readable text from this scanned page."

        with (
            patch("src.pdf_processor.is_tesseract_available", return_value=True),
            patch("src.pdf_processor._ocr_page_with_pymupdf", return_value=recognized),
        ):
            doc = extract_pdf(pdf_bytes, file_name="scan.pdf", enable_ocr=True)

        self.assertEqual(doc.pages[0].text, recognized)
        self.assertEqual(doc.ocr_pages, [1])
        self.assertEqual(doc.ocr_warning, "")


class TestChunker(unittest.TestCase):
    def test_single_short_page_stays_one_chunk(self):
        page = PageContent(page_number=5, text="Minimum attendance is 75%.", char_count=26, word_count=4, is_mostly_empty=False)
        chunks = chunk_page(page, chunk_size=200, chunk_overlap=40)
        self.assertEqual(len(chunks), 1)
        self.assertIn("75%", chunks[0])

    def test_chunk_document_preserves_exact_page_numbers(self):
        p1 = PageContent(
            page_number=1,
            text="Semester 1\n\n" + ("Course details for CS101. " * 20),
            char_count=530,
            word_count=82,
            is_mostly_empty=False,
        )
        p2 = PageContent(
            page_number=2,
            text="Attendance Policy\n\nMinimum attendance is 75% per subject.",
            char_count=57,
            word_count=8,
            is_mostly_empty=False,
        )
        doc = ProcessedDocument(
            doc_id="abc123def456",
            file_name="test.pdf",
            total_pages=2,
            non_empty_pages=2,
            total_chars=587,
            total_words=90,
            likely_scanned=False,
            pages=[p1, p2],
        )
        chunks = chunk_document(doc, chunk_size=220, chunk_overlap=40)
        self.assertGreater(len(chunks), 2)
        p1_chunks = [c for c in chunks if c.page_number == 1]
        p2_chunks = [c for c in chunks if c.page_number == 2]
        self.assertGreaterEqual(len(p1_chunks), 2)
        self.assertEqual(len(p2_chunks), 1)
        self.assertEqual(p2_chunks[0].heading_hint, "Attendance Policy")

    def test_invalid_overlap_raises(self):
        page = PageContent(1, "Some text here.", 15, 3, False)
        with self.assertRaises(ValueError):
            chunk_page(page, chunk_size=100, chunk_overlap=100)


class TestBM25AndFusion(unittest.TestCase):
    def test_bm25_prefers_exact_course_code(self):
        docs = [
            "Attendance must be at least 75% for all students.",
            "CS201 Data Structures covers trees, graphs, and dynamic programming.",
            "MA102 covers probability distributions and Bayes theorem.",
        ]
        index = BM25Index(docs)
        scores = index.score_all("What are the topics in CS201?")
        self.assertEqual(scores.index(max(scores)), 1)

    def test_tokenize_keeps_digits_and_removes_stopwords(self):
        tokens = tokenize("What is Rule 3.2 of the exam?")
        self.assertIn("rule", tokens)
        self.assertIn("3", tokens)
        self.assertIn("2", tokens)
        self.assertNotIn("the", tokens)

    def test_score_fusion_modes(self):
        vec = [0.2, 0.8]
        bm = [10.0, 0.0]
        _, vec_only = fuse_scores(vec, bm, mode="vector")
        self.assertEqual(vec_only, vec)

        norm_bm, hybrid = fuse_scores(vec, bm, mode="hybrid", vector_weight=0.5, bm25_weight=0.5)
        self.assertAlmostEqual(norm_bm[0], 1.0)
        self.assertAlmostEqual(hybrid[0], 0.6)
        self.assertAlmostEqual(hybrid[1], 0.4)


class TestGatingAndCitations(unittest.TestCase):
    def _chunk(self, page: int, vec_score: float, text: str = "Sample passage") -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=f"c_{page}",
            page_number=page,
            text=text,
            vector_score=vec_score,
            bm25_score=0.0,
            combined_score=vec_score,
        )

    def test_relevance_gate(self):
        low = [self._chunk(1, 0.18)]
        high = [self._chunk(2, 0.62)]
        self.assertFalse(passes_relevance_gate(low, min_similarity=0.32, use_gate=True))
        self.assertTrue(passes_relevance_gate(low, min_similarity=0.32, use_gate=False))
        self.assertTrue(passes_relevance_gate(high, min_similarity=0.32, use_gate=True))
        self.assertFalse(passes_relevance_gate([], min_similarity=0.32, use_gate=True))

    def test_extract_cited_pages_filters_hallucinated_pages(self):
        ans = "Minimum attendance is 75% [Page 5]. See also Page 99 and pages 12-13."
        self.assertEqual(extract_cited_pages(ans), [5, 12, 13, 99])
        self.assertEqual(extract_cited_pages(ans, valid_pages={5, 12}), [5, 12])

    def test_refusal_detection(self):
        self.assertTrue(is_refusal_response(NOT_FOUND_RESPONSE))
        self.assertTrue(is_refusal_response("Sorry, this is not mentioned in the uploaded document."))
        self.assertFalse(is_refusal_response("The minimum attendance is 75% [Page 5]."))
        long_summary = ("Project details: Code Snippet Manager built in Java. " * 6) + NOT_FOUND_RESPONSE
        self.assertFalse(is_refusal_response(long_summary))

    def test_param_warning_for_large_models(self):
        self.assertIsNone(estimate_param_warning("qwen2.5:3b"))
        self.assertIsNone(estimate_param_warning("llama3.2:1b"))
        self.assertIsNotNone(estimate_param_warning("qwen2.5:7b"))
        self.assertIsNotNone(estimate_param_warning("llama3:8b"))

    def test_overview_query_detection(self):
        self.assertTrue(is_overview_query("summarise the pdf"))
        self.assertTrue(is_overview_query("EXPLAIN THE PROJECT TO ME IN 500 WORDS"))
        self.assertTrue(is_overview_query("Can you give me a quick summary of this document?"))
        self.assertTrue(is_overview_query("What is this PDF about?"))
        self.assertFalse(is_overview_query("What is the university's hostel fee?"))
        self.assertFalse(is_overview_query("What is the minimum attendance?"))
        self.assertNotIn(NOT_FOUND_RESPONSE, OVERVIEW_SYSTEM_PROMPT)

    def test_code_extraction_query_detection(self):
        self.assertTrue(is_code_extraction_query("give me all the code present inside the pdf"))
        self.assertTrue(is_code_extraction_query("extract source code from the document"))
        self.assertTrue(is_code_extraction_query("show me the source code"))
        self.assertTrue(is_code_extraction_query("give me the source code"))
        self.assertTrue(is_code_extraction_query("GIVE ME ALL THTE CODE PRESNT IN THE pdf"))
        self.assertFalse(is_code_extraction_query("give me the FileSnippetStore code"))
        self.assertFalse(is_code_extraction_query("What is the minimum attendance?"))

    def test_critique_query_detection(self):
        self.assertTrue(is_critique_query("TELL ME THE FLAWS IN THIS PROJECT"))
        self.assertTrue(is_critique_query("What are the security limitations?"))
        self.assertFalse(is_critique_query("What is the minimum attendance?"))

    def test_extract_documented_gaps_keeps_future_and_current_state_with_page(self):
        chunks = [
            self._chunk(
                51,
                0.8,
                "Currently, files are stored on the server in their original form. "
                "Multi-Factor Authentication (MFA) is another important future addition.",
            ),
            self._chunk(
                14,
                0.7,
                "Existing systems have no rate limiting on login attempts. "
                "SecureVault offers significant scope for future enhancements.",
            ),
            self._chunk(51, 0.6, "Authentication (MFA) is another important future addition."),
        ]
        self.assertEqual(
            extract_documented_gaps(chunks),
            [
                (51, "Currently, files are stored on the server in their original form."),
                (51, "Multi-Factor Authentication (MFA) is another important future addition."),
            ],
        )

    def test_grounding_audit_flags_unsupported_numbers_and_pages(self):
        chunks = [self._chunk(5, 0.85, "Minimum attendance is 75% in each theory course.")]
        ans = "Minimum attendance is 75% [Page 5], or 99% under special policy [Page 12]."
        audit = audit_grounding(ans, chunks)
        self.assertEqual(audit.verified_pages, [5])
        self.assertEqual(audit.unverified_pages, [12])
        self.assertIn("99%", audit.unsupported_numbers)
        self.assertNotIn("75%", audit.unsupported_numbers)
        self.assertGreater(audit.lexical_overlap, 0.3)

    def test_config_signature_includes_chunker_version_and_excludes_llm(self):
        c1 = RAGConfig(llm_model="qwen2.5:3b", retrieval_mode="hybrid")
        c2 = RAGConfig(llm_model="llama3.2:3b", retrieval_mode="vector")
        c3 = RAGConfig(chunk_size=600)
        self.assertTrue(c1.signature().startswith(CHUNKER_VERSION))
        self.assertEqual(c1.signature(), c2.signature())
        self.assertNotEqual(c1.signature(), c3.signature())
        self.assertEqual(c1.min_similarity, DEFAULT_MIN_SIMILARITY)

    def test_collection_name_and_prompt(self):
        cfg = RAGConfig()
        name = make_collection_name("abc123def456", cfg.signature())
        self.assertLessEqual(len(name), 63)
        self.assertGreaterEqual(len(name), 3)
        prompt = build_user_prompt("What is attendance?", [self._chunk(5, 0.8, "75% attendance")])
        self.assertIn("SOURCE PAGE: 5", prompt)
        self.assertIn(NOT_FOUND_RESPONSE, SYSTEM_PROMPT)


class TestOCRCacheSignature(unittest.TestCase):
    def test_signature_changes_for_each_text_extraction_setting(self):
        baseline = make_index_cache_signature("config", True, "eng", False)
        self.assertNotEqual(
            baseline,
            make_index_cache_signature("config", False, "eng", False),
        )
        self.assertNotEqual(
            baseline,
            make_index_cache_signature("config", True, "deu", False),
        )
        self.assertNotEqual(
            baseline,
            make_index_cache_signature("config", True, "eng", True),
        )
        self.assertEqual(
            baseline,
            make_index_cache_signature("config", True, "eng", False),
        )


class TestBenchmarkScoring(unittest.TestCase):
    def test_answerable_accuracy_requires_grounded_answer_and_expected_citation(self):
        from eval.evaluate import answerable_answer_is_correct, citation_is_valid

        cited_pages = [5]
        unverified_citations: list[int] = []
        expected_pages = {5}
        citation_valid = citation_is_valid(
            cited_pages, unverified_citations, expected_pages
        )
        self.assertTrue(citation_valid)
        self.assertTrue(
            answerable_answer_is_correct(
                is_refusal=False,
                keyword_score=0.8,
                citation_valid=citation_valid,
                unsupported_numbers=[],
            )
        )
        self.assertFalse(
            citation_is_valid([3], [], expected_pages)
        )
        self.assertFalse(
            answerable_answer_is_correct(
                is_refusal=False,
                keyword_score=1.0,
                citation_valid=True,
                unsupported_numbers=["99%"],
            )
        )
        self.assertFalse(
            answerable_answer_is_correct(
                is_refusal=False,
                keyword_score=1.0,
                citation_valid=False,
                unsupported_numbers=[],
            )
        )


if __name__ == "__main__":
    unittest.main()
