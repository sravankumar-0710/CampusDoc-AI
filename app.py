"""CampusDoc AI — Private local document assistant (Streamlit UI).

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import uuid

import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_OLLAMA_HOST,
    EVAL_RESULTS_DIR,
    NOT_FOUND_RESPONSE,
    RAGConfig,
    SAMPLE_DOCS_DIR,
    ensure_directories,
)
from src.llm_client import OllamaError, estimate_param_warning
from src.rag_pipeline import CampusRAGPipeline, IndexedDocument
from src.vector_store import OllamaEmbeddingError, VectorStoreError

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="CampusDoc AI — Local university document assistant",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

STARTER_QUESTIONS: dict[str, str] = {
    ":material/menu_book: Third semester subjects": "What subjects are covered in the third semester?",
    ":material/event_available: Attendance rule": "What is the minimum attendance requirement?",
    ":material/grading: CIA vs ESE split": "How is the final mark split between CIA and ESE?",
    ":material/help: Hostel fee (unanswerable)": "What is the university's hostel fee?",
}


def init_state() -> None:
    """Initialize session state keys in one clear place."""
    ensure_directories()
    defaults: dict = {
        "indexed_doc": None,
        "messages": [],
        "last_upload_sig": None,
        "chat_session_id": uuid.uuid4().hex,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.cache_resource(show_spinner=False)
def _cached_pipeline(
    llm_model: str,
    embed_model: str,
    ollama_host: str,
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
    retrieval_mode: str,
    min_similarity: float,
    use_relevance_gate: bool,
    temperature: float,
) -> CampusRAGPipeline:
    cfg = RAGConfig(
        llm_model=llm_model,
        embed_model=embed_model,
        ollama_host=ollama_host,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        min_similarity=min_similarity,
        use_relevance_gate=use_relevance_gate,
        temperature=temperature,
    )
    return CampusRAGPipeline(config=cfg)


def build_pipeline(config: RAGConfig) -> CampusRAGPipeline:
    return _cached_pipeline(
        config.llm_model,
        config.embed_model,
        config.ollama_host,
        config.chunk_size,
        config.chunk_overlap,
        config.top_k,
        config.retrieval_mode,
        config.min_similarity,
        config.use_relevance_gate,
        config.temperature,
    )


@st.cache_data(ttl=10, show_spinner=False)
def load_benchmark_summaries() -> list[dict]:
    """Load saved evaluation JSON summaries from eval/results/."""
    summaries: list[dict] = []
    if not EVAL_RESULTS_DIR.exists():
        return summaries
    for path in sorted(EVAL_RESULTS_DIR.glob("*_summary.json")):
        try:
            summaries.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable benchmark summary %s: %s", path.name, exc)
    return summaries


def reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.chat_session_id = uuid.uuid4().hex


def switch_document(item: dict, config: RAGConfig) -> None:
    info = item.get("doc_info", {})
    st.session_state.indexed_doc = IndexedDocument(
        doc_id=info.get("doc_id", ""),
        file_name=info.get("file_name", item["name"]),
        collection_name=item["name"],
        total_pages=int(info.get("total_pages", 0)),
        non_empty_pages=int(info.get("total_pages", 0)),
        total_words=int(info.get("total_words", 0)),
        chunk_count=int(item["count"]),
        likely_scanned=False,
        from_cache=True,
        index_time_sec=0.0,
        config_signature=config.signature(),
    )
    reset_chat()


def delete_cached_document(pipeline: CampusRAGPipeline, col_name: str) -> None:
    try:
        pipeline.vector_store.delete_collection(col_name)
    except VectorStoreError as exc:
        st.session_state.last_store_error = str(exc)
        return
    active = st.session_state.indexed_doc
    if active and active.collection_name == col_name:
        st.session_state.indexed_doc = None
        reset_chat()


def render_sidebar() -> tuple[RAGConfig, CampusRAGPipeline, bool]:
    """Compact, calm sidebar with local status, tuning, and library."""
    with st.sidebar:
        st.title("CampusDoc AI", icon=":material/school:")
        st.caption("Private local RAG · Zero cloud APIs")

        # Session actions
        if st.session_state.indexed_doc:
            with st.container(horizontal=True):
                st.button(
                    "New chat",
                    icon=":material/add_comment:",
                    width="stretch",
                    on_click=reset_chat,
                    disabled=not st.session_state.messages,
                )
                if st.button(
                    "Change PDF",
                    icon=":material/swap_horiz:",
                    width="stretch",
                ):
                    st.session_state.indexed_doc = None
                    reset_chat()
                    st.rerun()

        # Model configuration (collapsed by default for a clean look)
        with st.expander("Local engine settings", icon=":material/dns:", expanded=False):
            ollama_host = st.text_input("Ollama host", value=DEFAULT_OLLAMA_HOST)
            llm_model = st.text_input("Chat model (<4B)", value=DEFAULT_LLM_MODEL)
            embed_model = st.text_input("Embedding model", value=DEFAULT_EMBED_MODEL)

        # Retrieval tuning — every control here affects the very next query immediately
        with st.expander("Retrieval & grounding", icon=":material/tune:", expanded=False):
            retrieval_mode = st.segmented_control(
                "Retrieval mode",
                options=["hybrid", "vector"],
                default="hybrid",
                format_func=lambda m: "Hybrid (Vector + BM25)" if m == "hybrid" else "Vector only",
                help="Hybrid combines semantic search with exact keyword matching.",
            ) or "hybrid"
            top_k = st.slider("Passages to retrieve", min_value=2, max_value=10, value=5)
            use_gate = st.toggle(
                "Relevance gate",
                value=True,
                help="Blocks off-topic queries before calling the LLM (skipped for summaries).",
            )
            min_similarity = st.slider(
                "Min cosine similarity",
                min_value=0.10,
                max_value=0.80,
                value=DEFAULT_MIN_SIMILARITY,
                step=0.02,
                disabled=not use_gate,
                help="Heuristic default for nomic-embed-text; calibrate per PDF/embedding model.",
            )
            temperature = st.slider("LLM temperature", 0.0, 0.7, 0.1, 0.05)

        config = RAGConfig(
            llm_model=llm_model.strip(),
            embed_model=embed_model.strip(),
            ollama_host=ollama_host.strip(),
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            min_similarity=min_similarity,
            use_relevance_gate=use_gate,
            temperature=temperature,
        )
        pipeline = build_pipeline(config)

        # Compact live status badge
        param_warn = estimate_param_warning(config.llm_model)
        if param_warn:
            st.warning(param_warn, title="Model size check")

        status = pipeline.check_ollama()
        ready = False
        if not status.running:
            st.badge("Ollama offline", icon=":material/error:", color="red")
            st.error(
                "Start Ollama locally and pull the models below.",
                title="Local engine not detected",
            )
            st.code(
                f"ollama serve\nollama pull {config.llm_model}\nollama pull {config.embed_model}",
                language="powershell",
            )
        else:
            has_llm = status.has_model(config.llm_model)
            has_embed = status.has_model(config.embed_model)
            if has_llm and has_embed:
                st.badge("Local engine ready", icon=":material/check_circle:", color="green")
                st.caption(f"`{config.llm_model}` · `{config.embed_model}`")
                ready = True
            else:
                st.badge("Model missing", icon=":material/warning:", color="orange")
                missing = []
                if not has_llm:
                    missing.append(f"ollama pull {config.llm_model}")
                if not has_embed:
                    missing.append(f"ollama pull {config.embed_model}")
                st.code("\n".join(missing), language="powershell")

        # Export conversation log when available
        assistant_rows = [
            {
                "timestamp": msg.get("timestamp", ""),
                "question": msg.get("question", ""),
                "answer": msg["content"],
                "cited_pages": ", ".join(str(p) for p in msg.get("cited_pages", [])),
                "is_refusal": msg.get("is_refusal", False),
                "total_time_s": msg.get("metrics", {}).get("total_time_sec", ""),
                "ram_mb": msg.get("metrics", {}).get("process_ram_mb", ""),
            }
            for msg in st.session_state.messages
            if msg["role"] == "assistant"
        ]
        if assistant_rows:
            csv_bytes = pd.DataFrame(assistant_rows).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export chat log (CSV)",
                data=csv_bytes,
                file_name="campusdoc_qa_log.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        if store_err := st.session_state.pop("last_store_error", None):
            st.error(store_err, title="Vector store error")

        # Cached local document library
        try:
            cached_cols = pipeline.vector_store.list_collections()
        except VectorStoreError as exc:
            st.error(str(exc), title="Vector store error")
            cached_cols = []
        if cached_cols:
            st.caption(f"Local library ({len(cached_cols)})")
            with st.container(gap="xsmall"):
                active_name = (
                    st.session_state.indexed_doc.collection_name
                    if st.session_state.indexed_doc
                    else None
                )
                for item in cached_cols:
                    info = item.get("doc_info", {})
                    label = info.get("file_name", item["name"])
                    is_active = item["name"] == active_name
                    col_doc, col_del = st.columns([5, 1], vertical_alignment="center", gap="xsmall")
                    display = f"**{label}**" if is_active else label
                    col_doc.button(
                        display,
                        type="tertiary",
                        icon=":material/description:",
                        wrap=False,
                        width="stretch",
                        key=f"use_{item['name']}",
                        on_click=switch_document,
                        args=(item, config),
                        help=f"{info.get('total_pages', '?')} pages · {item['count']} chunks",
                    )
                    col_del.button(
                        "",
                        icon=":material/delete:",
                        type="tertiary",
                        key=f"del_{item['name']}",
                        on_click=delete_cached_document,
                        args=(pipeline, item["name"]),
                        help="Remove from local vector cache",
                    )

        st.space("stretch")
        st.caption("All PDFs and vectors stay on this device inside `data/`.")

    return config, pipeline, ready


def process_pdf_bytes(
    pipeline: CampusRAGPipeline,
    pdf_bytes: bytes,
    file_name: str,
    overwrite: bool = False,
) -> None:
    """Index a PDF locally with clean progress feedback."""
    progress = st.progress(0.0, text=f"Reading {file_name}...")

    def on_progress(done: int, total: int) -> None:
        frac = done / total if total > 0 else 1.0
        progress.progress(frac, text=f"Embedding locally ({done}/{total} chunks)...")

    try:
        indexed, _ = pipeline.index_pdf(
            pdf_bytes,
            file_name=file_name,
            overwrite=overwrite,
            progress_callback=on_progress,
        )
        progress.empty()
        st.session_state.indexed_doc = indexed
        reset_chat()
        if indexed.from_cache:
            st.toast(f"Loaded '{file_name}' from local cache.", icon=":material/bolt:")
        else:
            st.toast(
                f"Indexed {indexed.total_pages} pages ({indexed.chunk_count} chunks).",
                icon=":material/check_circle:",
            )
    except OllamaEmbeddingError as exc:
        progress.empty()
        st.error(str(exc), title="Embedding failed")
    except Exception as exc:
        progress.empty()
        st.error(f"Failed to process PDF: {exc}", title="PDF error")


def render_assistant_message(msg: dict) -> None:
    """Render an assistant reply using native badges, compact steps, and cards."""
    is_refusal = msg.get("is_refusal", False)
    cited_pages = msg.get("cited_pages", [])
    unverified = msg.get("unverified_citations", [])
    unsupported_nums = msg.get("unsupported_numbers", [])
    lexical_overlap = msg.get("lexical_overlap")
    metrics = msg.get("metrics", {})
    sources = msg.get("sources", [])

    # Compact status header (ChatGPT/Claude-style collapsible step trace)
    if metrics:
        total_s = metrics["total_time_sec"]
        n_src = len(sources)
        gate_note = " · gated" if metrics.get("gated_out") else ""
        step_title = f"Answered in {total_s:.2f}s · {n_src} passages{gate_note}"
        with st.status(step_title, type="compact", state="complete"):
            with st.status(
                f"Retrieved {n_src} passages ({metrics['retrieval_time_sec']:.2f}s)",
                type="step",
                state="complete",
            ):
                if sources:
                    top_pages = ", ".join(f"p.{s['page_number']}" for s in sources)
                    st.caption(
                        f"Pages checked: {top_pages} · "
                        f"Best vector similarity: `{metrics.get('top_vector_score', 0.0):.3f}`"
                    )
            if metrics.get("gated_out"):
                with st.status(
                    "Relevance gate blocked off-topic query",
                    type="step",
                    state="complete",
                ):
                    st.caption("Skipped LLM call because no passage exceeded the threshold.")
            else:
                with st.status(
                    f"Generated grounded reply ({metrics['generation_time_sec']:.2f}s)",
                    type="step",
                    state="complete",
                ):
                    overlap_txt = (
                        f" · Lexical overlap: `{lexical_overlap * 100:.0f}%`"
                        if lexical_overlap is not None and not is_refusal
                        else ""
                    )
                    st.caption(f"Process RAM: `{metrics['process_ram_mb']:.0f} MB`{overlap_txt}")

    # Status pill row + answer
    with st.container(horizontal=True, gap="xsmall"):
        if is_refusal:
            st.badge("Not found in document", icon=":material/block:", color="orange")
        else:
            st.badge("Grounded in document", icon=":material/verified:", color="green")
        for p in cited_pages:
            st.badge(f"Page {p}", icon=":material/bookmark:", color="blue")

    st.markdown(msg["content"])

    if unverified:
        st.warning(
            f"The model mentioned page(s) {', '.join(str(p) for p in unverified)}, "
            "which were not among the retrieved passages.",
            title="Citation audit warning",
            icon=":material/warning:",
        )

    if unsupported_nums and not is_refusal:
        st.warning(
            f"Number(s) not found verbatim in retrieved passages: "
            f"`{', '.join(unsupported_nums)}`. Please double-check against the sources.",
            title="Fact audit warning (lexical check)",
            icon=":material/warning:",
        )

    if sources:
        exp_label = (
            f"Passages inspected ({len(sources)})"
            if is_refusal
            else f"View sources ({len(sources)} passages)"
        )
        with st.expander(exp_label, icon=":material/menu_book:", expanded=False):
            for rank, src in enumerate(sources, start=1):
                with st.container(border=True, gap="xsmall"):
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(f"**#{rank} · Page {src['page_number']}**")
                        st.caption(
                            f"combined `{src['combined_score']:.3f}` · "
                            f"vector `{src['vector_score']:.3f}` · "
                            f"bm25 `{src['bm25_score']:.3f}`"
                        )
                    st.text(src["text"])


def render_onboarding(
    config: RAGConfig, pipeline: CampusRAGPipeline, ollama_ready: bool
) -> None:
    """Clean, centered empty state before a document is uploaded."""
    st.space("medium")
    st.title("Chat privately with university PDFs", icon=":material/school:", text_alignment="center")
    st.caption(
        "Upload a handbook, syllabus, or regulation PDF. Answers run 100% locally with "
        "exact page citations and grounded refusals when information is missing.",
        text_alignment="center",
    )
    st.space("small")

    _, center, _ = st.columns([1, 2.6, 1])
    with center:
        with st.container(border=True):
            uploaded = st.file_uploader(
                "Upload a PDF document (40+ pages recommended)",
                type=["pdf"],
                help="Processed strictly on your local computer — never uploaded externally.",
            )
            sample_pdf_path = Path(SAMPLE_DOCS_DIR) / "AI_DS_Academic_Handbook_Sample.pdf"
            with st.container(horizontal=True):
                process_clicked = st.button(
                    "Process uploaded PDF",
                    type="primary",
                    icon=":material/upload_file:",
                    width="stretch",
                    disabled=(uploaded is None or not ollama_ready),
                )
                sample_clicked = st.button(
                    "Load 44-page sample handbook",
                    icon=":material/auto_stories:",
                    width="stretch",
                    disabled=not ollama_ready,
                )
            if not ollama_ready:
                st.caption("Start Ollama and pull the models in the sidebar to enable indexing.")

        if process_clicked and uploaded is not None:
            process_pdf_bytes(pipeline, uploaded.getvalue(), uploaded.name)
            st.rerun()

        if sample_clicked:
            if not sample_pdf_path.exists():
                try:
                    from src.sample_pdf import generate_sample_pdf

                    generate_sample_pdf(sample_pdf_path)
                except Exception as exc:
                    st.error(f"Could not generate sample PDF: {exc}", title="Sample PDF error")
                    return
            process_pdf_bytes(pipeline, sample_pdf_path.read_bytes(), sample_pdf_path.name)
            st.rerun()

    st.space("small")
    c1, c2, c3 = st.columns(3)
    with c1.card("100% private", icon=":material/shield:"):
        st.caption(f"Runs locally with `{config.llm_model}` on Ollama. Zero external API calls.")
    with c2.card("Exact citations", icon=":material/bookmark:"):
        st.caption("Page-preserving chunking links every answer back to exact PDF pages.")
    with c3.card("Low hallucination", icon=":material/verified:"):
        st.caption("Hybrid search, relevance gating, and citation audits catch unsupported claims.")


def render_chat_tab(
    config: RAGConfig, pipeline: CampusRAGPipeline, ollama_ready: bool
) -> None:
    active_doc: IndexedDocument | None = st.session_state.indexed_doc
    if active_doc is None:
        render_onboarding(config, pipeline, ollama_ready)
        return

    # Active document header + compact KPI strip
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(active_doc.file_name, icon=":material/description:")
        cache_tag = "Cached locally" if active_doc.from_cache else "Freshly indexed"
        st.badge(cache_tag, color="green" if active_doc.from_cache else "blue")

    with st.grid(4):
        st.metric("Pages", active_doc.total_pages, border=True, height="stretch")
        st.metric("Chunks", active_doc.chunk_count, border=True, height="stretch")
        st.metric("Words", f"{active_doc.total_words:,}", border=True, height="stretch")
        st.metric(
            "Retrieval",
            "Hybrid" if config.retrieval_mode == "hybrid" else "Vector",
            border=True,
            height="stretch",
        )

    if active_doc.ocr_pages:
        st.caption(
            f":material/document_scanner: Local OCR extracted text from {len(active_doc.ocr_pages)} "
            f"scanned page(s): {', '.join(str(p) for p in active_doc.ocr_pages[:15])}"
        )

    if active_doc.likely_scanned:
        warn_body = active_doc.ocr_warning or (
            "Very little selectable text was found in this PDF. Install Tesseract OCR to enable local OCR."
        )
        st.warning(
            warn_body,
            title="Possibly scanned document",
            icon=":material/document_scanner:",
        )

    # Chat history
    for msg in st.session_state.messages:
        avatar = ":material/person:" if msg["role"] == "user" else ":material/school:"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant_message(msg)

    # Chat input pinned to the bottom
    prompt = st.chat_input(
        f"Ask a question about {active_doc.file_name}...",
        submit_mode="disable",
        disabled=not ollama_ready,
    )

    # Starter suggestion pills when conversation is empty
    if not st.session_state.messages:
        suggestions_slot = st.empty()
        with suggestions_slot.container():
            st.caption("Try a starter question:")
            picked = st.pills(
                "Starter questions",
                list(STARTER_QUESTIONS.keys()),
                label_visibility="collapsed",
                key=f"starters_{st.session_state.chat_session_id}",
            )
            if picked:
                prompt = STARTER_QUESTIONS[picked]
        if prompt:
            suggestions_slot.empty()

    if not prompt:
        return

    if not ollama_ready:
        st.error("Please start Ollama and pull the configured models first.", title="Engine offline")
        return

    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=":material/school:"):
        with st.status(":shimmer[Searching document and verifying sources...]", type="compact") as live_status:
            try:
                resp = pipeline.ask(active_doc.collection_name, prompt)
                live_status.update(
                    label=f"Answered in {resp.metrics.total_time_sec:.2f}s",
                    state="complete",
                )
            except (OllamaError, OllamaEmbeddingError) as exc:
                live_status.update(label="Query failed", state="error")
                st.error(str(exc), title="Generation failed")
                return
            except Exception as exc:
                live_status.update(label="Unexpected error", state="error")
                st.error(f"Unexpected error: {exc}", title="Error")
                return

        msg_payload = {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "question": prompt,
            "content": resp.answer or NOT_FOUND_RESPONSE,
            "cited_pages": resp.cited_pages,
            "unverified_citations": resp.unverified_citations,
            "unsupported_numbers": resp.unsupported_numbers,
            "lexical_overlap": resp.lexical_overlap,
            "is_refusal": resp.is_refusal,
            "sources": [
                {
                    "chunk_id": s.chunk_id,
                    "page_number": s.page_number,
                    "heading_hint": s.heading_hint,
                    "text": s.text,
                    "vector_score": s.vector_score,
                    "bm25_score": s.bm25_score,
                    "combined_score": s.combined_score,
                }
                for s in resp.sources
            ],
            "metrics": {
                "retrieval_time_sec": resp.metrics.retrieval_time_sec,
                "generation_time_sec": resp.metrics.generation_time_sec,
                "total_time_sec": resp.metrics.total_time_sec,
                "process_ram_mb": resp.metrics.process_ram_mb,
                "top_vector_score": resp.metrics.top_vector_score,
                "gated_out": resp.metrics.gated_out,
            },
        }
        st.session_state.messages.append(msg_payload)
        st.rerun()


def render_benchmarks_tab() -> None:
    """Display saved 25-question evaluation runs cleanly."""
    st.subheader("Evaluation benchmarks", icon=":material/analytics:")
    st.caption(
        "Results loaded directly from `eval/results/*_summary.json` "
        "(generated by `python -m eval.evaluate`)."
    )

    summaries = load_benchmark_summaries()
    if not summaries:
        st.info(
            "Run `python -m eval.evaluate` to populate accuracy, refusal, latency, and RAM metrics.",
            title="No benchmark runs yet",
            icon=":material/info:",
        )
        return

    latest = max(summaries, key=lambda s: s.get("overall_accuracy", 0.0))
    with st.grid(4):
        st.metric(
            "Best overall accuracy",
            f"{latest['overall_accuracy'] * 100:.0f}%",
            delta=latest["run_name"],
            delta_color="off",
            border=True,
            height="stretch",
        )
        ref = latest.get("unanswerable_refusal_rate")
        st.metric(
            "Unanswerable refusal",
            f"{ref * 100:.0f}%" if ref is not None else "—",
            border=True,
            height="stretch",
        )
        hit = latest.get("retrieval_hit_rate")
        st.metric(
            "Retrieval hit@k",
            f"{hit * 100:.0f}%" if hit is not None else "—",
            border=True,
            height="stretch",
        )
        st.metric(
            "Avg latency",
            f"{latest['avg_total_time_sec']:.2f}s",
            border=True,
            height="stretch",
        )

    rows = [
        {
            "Run": s["run_name"],
            "Mode": s["config"].get("retrieval_mode", ""),
            "Gate": s["config"].get("use_relevance_gate", False),
            "Overall %": round(s["overall_accuracy"] * 100, 1),
            "Easy %": round((s["easy_accuracy"] or 0) * 100, 1),
            "Hard %": round((s["hard_accuracy"] or 0) * 100, 1),
            "Refusal %": round((s["unanswerable_refusal_rate"] or 0) * 100, 1),
            "Hit@k %": round((s["retrieval_hit_rate"] or 0) * 100, 1),
            "Latency (s)": s["avg_total_time_sec"],
            "Peak RAM (MB)": s["peak_ram_mb"],
        }
        for s in summaries
    ]
    df = pd.DataFrame(rows).sort_values("Overall %", ascending=False)
    st.dataframe(
        df,
        hide_index=True,
        alt="Comparison of saved CampusDoc AI evaluation runs by accuracy, refusal, hit rate, latency, and RAM",
    )

    chart_df = df.set_index("Run")[["Overall %", "Easy %", "Hard %", "Refusal %"]]
    st.bar_chart(
        chart_df,
        height=280,
        alt="Accuracy and refusal rates across CampusDoc AI evaluation runs",
    )


def render_architecture_tab() -> None:
    """Visual card grid explaining the local RAG pipeline."""
    st.subheader("How CampusDoc AI works", icon=":material/account_tree:")
    st.caption("Every step executes locally on your machine — no university PDF leaves this device.")

    steps = [
        ("1. Extract PDF", ":material/picture_as_pdf:", "PyMuPDF reads every page, cleans hyphenation artifacts, detects scanned files, and preserves exact 1-indexed page numbers."),
        ("2. Page-aware chunking", ":material/content_cut:", "Each page is split independently into overlapping paragraph chunks so every passage maps unambiguously to one PDF page."),
        ("3. Local embeddings", ":material/hub:", "Ollama's `nomic-embed-text` embeds chunks locally and caches them in ChromaDB keyed by SHA-256 file hash."),
        ("4. Hybrid retrieval", ":material/search:", "Combines cosine similarity (meaning) with pure-Python Okapi BM25 (exact course codes like `CS201` and rules)."),
        ("5. Relevance gate", ":material/shield:", "Blocks off-topic questions before calling the LLM whenever no chunk meets the cosine similarity threshold."),
        ("6. Grounded answer & audit", ":material/verified:", "`qwen2.5:3b` (<4B params) answers from `<source page=\"X\">` blocks only, and a regex audit flags any unverified page citation."),
    ]
    with st.grid(3):
        for title, icon, desc in steps:
            with st.card(title, icon=icon):
                st.caption(desc)

    st.space("small")
    with st.container(border=True):
        st.markdown("**Run your own A/B evaluation**")
        st.code(
            "python -m eval.evaluate --pdf sample_docs/AI_DS_Academic_Handbook_Sample.pdf "
            "--questions eval/questions_sample.json --run-name my_run --retrieval-mode hybrid",
            language="powershell",
        )


def main() -> None:
    init_state()
    config, pipeline, ollama_ready = render_sidebar()
    tab_chat, tab_bench, tab_arch = st.tabs(
        [
            ":material/chat: Ask document",
            ":material/analytics: Benchmarks",
            ":material/account_tree: How it works",
        ]
    )
    with tab_chat:
        render_chat_tab(config, pipeline, ollama_ready)
    with tab_bench:
        render_benchmarks_tab()
    with tab_arch:
        render_architecture_tab()


if __name__ == "__main__":
    main()
