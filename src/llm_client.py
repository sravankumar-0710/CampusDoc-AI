"""Local Ollama LLM client, grounded RAG prompts, and citation helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterator

import httpx

from .config import DEFAULT_LLM_MODEL, DEFAULT_OLLAMA_HOST, NOT_FOUND_RESPONSE
from .vector_store import RetrievedChunk

SYSTEM_PROMPT = f"""You are CampusDoc AI, a helpful, document-grounded university assistant.

Instructions:
1. Read ALL provided sources carefully before answering.
2. Answer using ONLY facts stated in the sources — do not use outside knowledge or invent numbers, dates, fees, or course codes.
3. Combine relevant facts across multiple sources if needed, even when the question is phrased differently from the document.
4. Always write a complete answer sentence (never return only a page number). Put inline citations like [Page 12] at the end of the fact.
5. For every citation [Page X], copy X strictly from the `SOURCE PAGE` header above that text — NEVER confuse a section number (e.g. "7. Academic Integrity") or rule number (e.g. "Rule 3.2") with the page number.
6. Only if the topic is truly absent from every source, reply with exactly:
{NOT_FOUND_RESPONSE}"""

OVERVIEW_SYSTEM_PROMPT = """You are CampusDoc AI, a helpful, document-grounded university assistant.

Instructions:
1. Read ALL provided document sources carefully — they are sampled across the document from start to end.
2. Write a thorough, clear, well-structured overview or explanation using ONLY facts stated in the provided sources.
3. Follow any requested format or length (such as bullet points or an approximate word count).
4. Put inline citations like [Page 12] at the end of key facts, copying X strictly from each `SOURCE PAGE` header.
5. Never invent facts, numbers, or names outside the provided sources. If a specific detail was not included in the sampled pages, simply skip it rather than adding a refusal message."""

CRITIQUE_SYSTEM_PROMPT = """You are CampusDoc AI, a careful document-grounded reviewer.

Instructions:
1. Review the supplied passages for the project's stated limitations, missing controls, risks, and evidence gaps.
2. Separate limitations explicitly stated in the document from concerns inferred because the document does not show evidence for them. Label inferences as "not demonstrated in the report", not as confirmed defects.
3. Do not confuse weaknesses of prior or existing systems with weaknesses of the proposed project.
4. Cite every point with the exact SOURCE PAGE header, using inline citations like [Page 12].
5. Do not invent implementation details, test results, or vulnerabilities. If the passages do not support a useful critique, say what evidence is missing."""

_PAGE_CITATION_RE = re.compile(r"\[?\b[Pp]ages?\s+(\d{1,4})(?:\s*[-–,]\s*(\d{1,4}))?\]?")

_OVERVIEW_QUERY_RE = re.compile(
    r"\b("
    r"summari[sz]e|summary|overview|tl;?dr|synopsis|abstract|walk\s+me\s+through|"
    r"main\s+(topics?|points?|ideas?|themes?|sections?|features?)|"
    r"key\s+(takeaways?|points?|features?|highlights?)|"
    r"what\s+is\s+(this|the)\s+(pdf|doc|document|file|paper|report|handbook|book|project|system|app)\s+about|"
    r"tell\s+me\s+about\s+(this|the)\s+(pdf|doc|document|file|paper|report|handbook|book|project|system|app)|"
    r"give\s+(me\s+)?(a\s+)?(brief|short|quick|detailed|full)?\s*(summary|overview|rundown|explanation)|"
    r"(explain|describe)\s+(this|the)\s+(pdf|doc|document|file|paper|report|handbook|book|project|system|app|whole\s+document)"
    r")\b",
    re.IGNORECASE,
)


_CODE_DUMP_RE = re.compile(
    r"\b("
    r"(all|every|extract|dump|list)\s+(the\s+)?(source\s+)?code|"
    r"(show|give|get|find|pull)\s+(me\s+)?(the\s+)?source\s+code|"
    r"(source\s+)?code\s+(present|inside|in|from)\s+(the|this)\s+(pdf|doc|document|file|report|paper)"
    r")\b",
    re.IGNORECASE,
)

_CODE_DUMP_BROAD_RE = re.compile(
    r"\b(all|every|extract|dump|list|show|give|get|find|pull)\b"
    r".{0,80}\bcode\b.{0,80}\b(pdf|doc|document|file|report|paper)\b",
    re.IGNORECASE,
)

_CRITIQUE_QUERY_RE = re.compile(
    r"\b(flaw|flaws|weakness|weaknesses|limitation|limitations|shortcoming|"
    r"shortcomings|risk|risks|issue|issues|problem|problems|critique|"
    r"gaps?|improv(?:e|ement|ements))\b",
    re.IGNORECASE,
)

_DOCUMENTED_GAP_RE = re.compile(
    r"\b(currently|not yet|one major enhancement is|future addition|"
    r"can be extended with|adding [\w-]+|addition of|would make|would provide)\b",
    re.IGNORECASE,
)


def is_overview_query(question: str) -> bool:
    """Return True for broad whole-document summary/overview questions."""
    return bool(_OVERVIEW_QUERY_RE.search(question.strip()))


def is_code_extraction_query(question: str) -> bool:
    """Return True when the user broadly asks for code listings across the whole PDF."""
    question = question.strip()
    return bool(
        _CODE_DUMP_RE.search(question) or _CODE_DUMP_BROAD_RE.search(question)
    )


def is_critique_query(question: str) -> bool:
    """Return True when a user asks to review limitations, risks, or flaws."""
    return bool(_CRITIQUE_QUERY_RE.search(question.strip()))


def extract_documented_gaps(chunks: list[RetrievedChunk]) -> list[tuple[int, str]]:
    """Extract explicit current-state and future-work statements with their pages."""
    findings: list[tuple[int, str]] = []
    seen: dict[str, int] = {}
    for chunk in chunks:
        text = " ".join(chunk.text.split())
        heading = chunk.heading_hint.strip()
        if heading and text.casefold().startswith(heading.casefold()):
            text = text[len(heading):].strip()
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text):
            sentence = sentence.strip(" •-\t")
            if len(sentence.split()) < 6 or not _DOCUMENTED_GAP_RE.search(sentence):
                continue
            normalized = re.sub(r"\bmulti[- ]factor\b", "", sentence.casefold())
            normalized = re.sub(r"[\W_]+", " ", normalized).strip()
            if normalized in seen:
                index = seen[normalized]
                if len(sentence.split()) > len(findings[index][1].split()):
                    findings[index] = (chunk.page_number, sentence)
                continue
            seen[normalized] = len(findings)
            findings.append((chunk.page_number, sentence))
            if len(findings) == 8:
                return findings
    return findings


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


@dataclass(frozen=True)
class OllamaStatus:
    """Health check summary for the local Ollama server."""

    running: bool
    host: str
    models: list[str]
    error: str = ""

    def has_model(self, model_name: str) -> bool:
        target = model_name.strip().lower()
        target_base = target.split(":")[0]
        for installed in self.models:
            inst = installed.strip().lower()
            if inst == target:
                return True
            # Handle default ":latest" tags gracefully
            if ":" not in target and inst == f"{target_base}:latest":
                return True
            if target.endswith(":latest") and inst.split(":")[0] == target_base:
                return True
        return False


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved passages with unambiguous SOURCE PAGE headers."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"<source id=\"{idx}\" page=\"{chunk.page_number}\">  (SOURCE PAGE: {chunk.page_number})"
        sections.append(f"{header}\n{chunk.text.strip()}\n</source>")
    return "\n\n".join(sections)


def build_user_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    is_overview: bool = False,
    is_critique: bool = False,
) -> str:
    """Build the grounded user message containing only retrieved document context."""
    context = build_context_block(chunks)
    if is_overview:
        return (
            "DOCUMENT SOURCES (sampled across the document):\n"
            f"{context}\n\n"
            f"QUESTION: {question.strip()}\n\n"
            "Provide a clear, structured summary of the document using ONLY the sampled "
            "sources above: state what the document is about, list its main sections/topics "
            "with bullet points, and include inline [Page X] citations copied from each "
            "`SOURCE PAGE` header. Do not invent details outside these sources."
        )
    if is_critique:
        return (
            "DOCUMENT PASSAGES SELECTED FOR PROJECT REVIEW:\n"
            f"{context}\n\n"
            f"QUESTION: {question.strip()}\n\n"
            "Review the project using these passages. Separate limitations explicitly "
            "admitted by the document from concerns that are simply not demonstrated in "
            "the report. Do not mistake problems attributed to existing systems for "
            "problems in this project. Give at most five concise, actionable findings "
            "and cite each one using the exact SOURCE PAGE number. Do not claim a "
            "vulnerability is confirmed unless the passages establish it."
        )
    return (
        "DOCUMENT PASSAGES:\n"
        f"{context}\n\n"
        f"QUESTION: {question.strip()}\n\n"
        "Using the relevant facts from the passages above, answer the question clearly "
        "and cite the exact page number(s) like [Page X]. Do not guess facts that are absent."
    )


def extract_cited_pages(answer: str, valid_pages: set[int] | None = None) -> list[int]:
    """Extract sorted unique page numbers cited in the generated answer.

    If `valid_pages` is provided, only returns citations that actually appeared
    in the retrieved context (helps catch hallucinated page numbers).
    """
    found: set[int] = set()
    for match in _PAGE_CITATION_RE.finditer(answer):
        p1 = int(match.group(1))
        found.add(p1)
        if match.group(2):
            p2 = int(match.group(2))
            found.add(p2)
    if valid_pages is not None:
        found = {p for p in found if p in valid_pages}
    return sorted(found)


def is_refusal_response(answer: str) -> bool:
    """Return True if the model declined to answer because info wasn't found.

    Checks length/prefix so a full multi-bullet answer that accidentally ends
    with a trailing disclaimer isn't misclassified as a refusal.
    """
    stripped = answer.strip()
    if not stripped:
        return True
    normalized = " ".join(stripped.lower().split())
    target = " ".join(NOT_FOUND_RESPONSE.lower().strip().split())
    if normalized == target or normalized.startswith(target):
        return True
    # Long substantive answers (>220 chars) are not refusals even if they mention missing info
    if len(stripped) > 220:
        return False
    if target in normalized:
        return True
    refusal_phrases = (
        "couldn't find this information",
        "could not find this information",
        "not mentioned in the uploaded document",
        "not provided in the uploaded document",
        "not found in the provided passages",
        "not contain this information",
        "does not mention",
        "no information about",
    )
    return any(phrase in normalized for phrase in refusal_phrases)


_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_AUDIT_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "can", "will", "into", "about", "more",
        "page", "pages", "document", "uploaded", "source", "sources", "based", "states",
        "according", "following", "also", "such", "may", "must", "only", "under",
        "per", "all", "its", "their", "your", "there", "which", "when", "where",
    }
)


@dataclass(frozen=True)
class GroundingAudit:
    """Heuristic lexical grounding & citation audit for a generated answer.

    NOTE: This is a fast lexical/numeric check against retrieved source text,
    NOT a neural NLI entailment model. It flags unsupported numbers and low
    term overlap so users can inspect claims critically.
    """

    verified_pages: list[int]
    unverified_pages: list[int]
    lexical_overlap: float  # [0, 1] fraction of answer content words in retrieved sources
    unsupported_numbers: list[str]  # numbers in answer absent from retrieved sources


def audit_grounding(answer: str, chunks: list[RetrievedChunk]) -> GroundingAudit:
    """Audit page citations, numeric claims, and content-word overlap vs. sources."""
    retrieved_pages = {c.page_number for c in chunks}
    all_cited = extract_cited_pages(answer)
    verified = [p for p in all_cited if p in retrieved_pages]
    unverified = [p for p in all_cited if p not in retrieved_pages]

    source_blob = "\n".join(c.text for c in chunks).lower()
    source_words = set(_WORD_RE.findall(source_blob))
    # Strip inline [Page X] tags before auditing words and numbers
    answer_body = _PAGE_CITATION_RE.sub(" ", answer)
    answer_words = [
        w for w in _WORD_RE.findall(answer_body.lower()) if w not in _AUDIT_STOPWORDS
    ]
    if answer_words:
        matched = sum(1 for w in answer_words if w in source_words)
        overlap = round(matched / len(answer_words), 3)
    else:
        overlap = 1.0

    source_nums = {n.replace(",", "") for n in _NUMBER_RE.findall(source_blob)}
    # Also allow cited valid page numbers & single-digit list numbering ("1", "2", ...)
    unsupported_nums: list[str] = []
    seen: set[str] = set()
    for raw_num in _NUMBER_RE.findall(answer_body):
        norm = raw_num.replace(",", "")
        if norm in seen:
            continue
        seen.add(norm)
        # Skip single digits like bullet/list numbers "1", "2" unless it's a percentage
        if len(norm) == 1 and not norm.endswith("%"):
            continue
        if norm not in source_nums and norm.rstrip("%") not in {s.rstrip("%") for s in source_nums}:
            unsupported_nums.append(raw_num)

    return GroundingAudit(
        verified_pages=verified,
        unverified_pages=unverified,
        lexical_overlap=overlap,
        unsupported_numbers=unsupported_nums,
    )


def estimate_param_warning(model_name: str) -> str | None:
    """Warn softly if a user configures a model that looks >= 4B parameters."""
    match = re.search(r":(\d+(?:\.\d+)?)b\b", model_name.lower())
    if match:
        size_b = float(match.group(1))
        if size_b >= 4.0:
            return (
                f"Configured model '{model_name}' appears to be {size_b:g}B parameters. "
                "The assignment specifies a local LLM with fewer than 4B parameters "
                "(e.g., qwen2.5:3b)."
            )
    return None


class OllamaClient:
    """Minimal REST client for local Ollama inference (zero extra SDK needed)."""

    def __init__(
        self,
        model: str = DEFAULT_LLM_MODEL,
        host: str = DEFAULT_OLLAMA_HOST,
        timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def health_check(self) -> OllamaStatus:
        """Check whether Ollama is reachable and list locally downloaded models."""
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{self.host}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return OllamaStatus(running=True, host=self.host, models=models)
        except Exception as exc:
            return OllamaStatus(
                running=False,
                host=self.host,
                models=[],
                error=str(exc),
            )

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        temperature: float = 0.1,
        max_tokens: int = 512,
        num_ctx: int = 4096,
        is_overview: bool = False,
        is_critique: bool = False,
    ) -> str:
        """Generate a single grounded answer using Ollama's /api/chat endpoint."""
        if is_overview:
            sys_prompt = OVERVIEW_SYSTEM_PROMPT
        elif is_critique:
            sys_prompt = CRITIQUE_SYSTEM_PROMPT
        else:
            sys_prompt = SYSTEM_PROMPT
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": build_user_prompt(
                        question,
                        chunks,
                        is_overview=is_overview,
                        is_critique=is_critique,
                    ),
                },
            ],
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": num_ctx,
            },
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.host}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                return str(data.get("message", {}).get("content", "")).strip()
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Could not connect to Ollama at {self.host}. "
                "Start Ollama and make sure the model is pulled."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"Ollama chat error ({exc.response.status_code}) for model "
                f"'{self.model}': {exc.response.text}. Run: ollama pull {self.model}"
            ) from exc

    def stream_generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        temperature: float = 0.1,
        max_tokens: int = 512,
        num_ctx: int = 4096,
    ) -> Iterator[str]:
        """Yield answer tokens as they are generated by Ollama."""
        payload = {
            "model": self.model,
            "stream": True,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, chunks)},
            ],
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": num_ctx,
            },
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream("POST", f"{self.host}/api/chat", json=payload) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Could not connect to Ollama at {self.host}. "
                "Start Ollama and make sure the model is pulled."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"Ollama streaming error ({exc.response.status_code}) for model "
                f"'{self.model}': {exc.response.text}"
            ) from exc
