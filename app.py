from __future__ import annotations

import logging
import shutil
from pathlib import Path

import streamlit as st

from ingest import ingest_documents
from src.answerability import validate_answer
from src.answer_generator import answer_question, is_local_fallback_available, is_ollama_available
from src.config import (
    DEFAULT_TOP_K,
    DOCUMENTS_DIR,
    MAX_UPLOAD_SIZE_MB,
    NOT_FOUND_MESSAGE,
    PDF_LIBRARY_DIR,
    UPLOADS_DIR,
    ensure_directories,
)
from src.intent_entities import analyze_question
from src.ocr import is_ocr_available
from src.pdf_loader import find_document_files
from src.retriever import retrieve
from src.sample_data import create_synthetic_demo_pdfs
from src.utils import format_citation, save_uploaded_file
from src.vector_store import clear_index, count_documents, index_has_documents


st.set_page_config(page_title="Policy Genius Search", layout="wide")
ensure_directories()
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")


def pdf_library_files() -> list[Path]:
    ensure_directories()
    return sorted(PDF_LIBRARY_DIR.glob("*.pdf"))


def active_pdf_files() -> list[Path]:
    ensure_directories()
    return sorted(DOCUMENTS_DIR.glob("*.pdf"))


def activate_pdfs_for_indexing(source_pdfs: list[Path]) -> list[Path]:
    """Stage the selected library PDFs in data/documents for the next index rebuild."""
    ensure_directories()
    for active_pdf in active_pdf_files():
        active_pdf.unlink()

    activated: list[Path] = []
    for source_pdf in source_pdfs:
        target = DOCUMENTS_DIR / source_pdf.name
        shutil.copy2(source_pdf, target)
        activated.append(target)
    return activated


def activate_pdf_for_indexing(source_pdf: Path) -> Path:
    """Backward-compatible helper for staging one PDF."""
    return activate_pdfs_for_indexing([source_pdf])[0]


def render_sidebar() -> str:
    st.sidebar.title("Policy Genius Search")
    page = st.sidebar.radio("Go to", ["Documents", "Search", "About"])

    st.sidebar.divider()
    st.sidebar.subheader("Status")
    st.sidebar.write(f"Indexed chunks: **{count_documents()}**")
    st.sidebar.write("Vector database: **Ready**" if index_has_documents() else "Vector database: **Not built**")
    st.sidebar.write("OCR: **Available**" if is_ocr_available() else "OCR: **Not available**")
    st.sidebar.write("Ollama: **Available**" if is_ollama_available() else "Ollama: **Not detected**")
    st.sidebar.write(
        "Local LLM fallback: **Cached**"
        if is_local_fallback_available()
        else "Local LLM fallback: **Not cached**"
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Use public or synthetic demo PDFs only. Do not upload confidential, private, "
        "or customer-specific policy documents unless you have written permission."
    )
    return page


def render_documents_page() -> None:
    st.title("Documents")
    st.write(
        "Upload PDFs or scanned images, create synthetic demo PDFs, then process the documents "
        "into a local ChromaDB vector database."
    )

    st.subheader("PDF Test Source")
    library_files = pdf_library_files()
    active_files = active_pdf_files()
    if active_files:
        st.write("Active PDF for indexing:")
        for active_file in active_files:
            st.write(f"- `{active_file.name}`")
    else:
        st.info("No active PDF is currently staged in `data/documents`.")

    if library_files:
        selected_pdf_names = st.multiselect(
            "Select library PDFs to stage for indexing",
            [path.name for path in library_files],
            default=[path.name for path in active_files if path.name in {library.name for library in library_files}],
        )
        if st.button("Activate Selected PDFs"):
            selected_pdfs = [PDF_LIBRARY_DIR / name for name in selected_pdf_names]
            activated_paths = activate_pdfs_for_indexing(selected_pdfs)
            clear_index()
            if activated_paths:
                names = ", ".join(f"`{path.name}`" for path in activated_paths)
                st.success(
                    f"Activated {names} and cleared the existing index. "
                    "Use Process Documents to index the selected PDF set."
                )
            else:
                st.info("No library PDFs are staged. Uploaded files can still be indexed.")
    else:
        st.warning("No PDFs found in `data/pdf_library`.")

    uploaded_files = st.file_uploader(
        "Upload PDF documents or scanned images",
        type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        accept_multiple_files=True,
        help=f"Each uploaded PDF should be {MAX_UPLOAD_SIZE_MB} MB or smaller for this beginner demo.",
    )

    if uploaded_files:
        st.info(f"{len(uploaded_files)} file(s) selected. Save them before processing.")
        if st.button("Save Uploaded Files"):
            saved_files = []
            for uploaded_file in uploaded_files:
                saved_path = save_uploaded_file(uploaded_file, UPLOADS_DIR)
                saved_files.append(saved_path.name)
            st.success(f"Saved {len(saved_files)} uploaded file(s).")
            st.write(saved_files)

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Create Synthetic Demo PDFs"):
            created = create_synthetic_demo_pdfs()
            if created:
                st.success(
                    f"Created {len(created)} synthetic demo PDF(s) in "
                    "`data/synthetic_samples`. They are not indexed automatically."
                )
            else:
                st.info("Synthetic demo PDFs already exist in `data/synthetic_samples`.")

    with col2:
        if st.button("Process Documents", type="primary"):
            with st.spinner("Extracting text, chunking pages, and creating embeddings..."):
                result = ingest_documents(clear=False, create_samples=False)
            show_ingestion_result(result)

    with col3:
        if st.button("Clear And Rebuild Index"):
            with st.spinner("Clearing and rebuilding the vector database..."):
                try:
                    result = ingest_documents(clear=True, create_samples=False)
                except PermissionError as exc:
                    st.error(str(exc))
                else:
                    show_ingestion_result(result)

    st.subheader("Available Document Files")
    documents = find_document_files()
    if not documents:
        st.info("No PDFs or images found yet. Upload files or create synthetic demo PDFs.")
    else:
        for document in documents:
            location = "active PDF" if document.parent == DOCUMENTS_DIR else "uploads"
            st.write(f"- `{document.name}` in `{location}`")

    if st.button("Clear Index Only"):
        try:
            clear_index()
        except PermissionError as exc:
            st.error(str(exc))
        else:
            st.success("The local vector database was cleared.")


def show_ingestion_result(result: dict) -> None:
    st.success("Processing complete.")
    st.write(f"Pages loaded: **{result['pages_loaded']}**")
    st.write(f"Chunks indexed this run: **{result['chunks_indexed']}**")
    st.write(f"Total indexed chunks: **{result['total_indexed_chunks']}**")

    if result["warnings"]:
        with st.expander("Warnings", expanded=True):
            for warning in result["warnings"]:
                st.warning(warning)


def render_search_page() -> None:
    st.title("Search")
    st.write(
        "Ask a question in normal English. The app answers only from retrieved document text "
        "and always shows citations."
    )

    question = st.text_input("Question", placeholder="Can a whole life policy owner take a loan?")
    if st.button("Search", type="primary"):
        query_analysis = analyze_question(question)
        chunks, error = retrieve(question, top_k=DEFAULT_TOP_K)

        if question.strip():
            with st.expander("Debug: query intent and entities"):
                st.json(query_analysis.as_dict())

        if error:
            st.warning(error)
            return

        answer, used_llm = answer_question(question, chunks, use_ollama=True)
        source_texts = [chunk.get("text", "") for chunk in chunks]
        answerability = validate_answer(
            question,
            answer,
            query_analysis=query_analysis,
            source_texts=source_texts,
        )
        if question.strip():
            with st.expander("Debug: answerability gate"):
                st.json(answerability.as_dict())

        st.subheader("Answer")
        if answer == NOT_FOUND_MESSAGE:
            st.warning(answer)
        else:
            st.write(answer)

        st.subheader("Source Citations")
        if not chunks:
            st.info("No source citations were found.")
        else:
            for index, chunk in enumerate(chunks, start=1):
                metadata = chunk["metadata"]
                score = chunk.get("relevance_score")
                with st.expander(f"Source {index}: {format_citation(metadata)}", expanded=index == 1):
                    if score is not None:
                        st.write(f"Combined relevance score: **{float(score):.3f}**")
                    if metadata.get("extraction_method") == "ocr":
                        st.caption(f"Extracted with OCR ({metadata.get('ocr_engine', 'local OCR')}).")
                    if chunk.get("debug"):
                        st.caption(
                            "Matched terms: "
                            + (
                                ", ".join(chunk["debug"].get("matched_terms", []))
                                or "none"
                            )
                        )
                    st.write(chunk["text"])
                    st.caption(f"File reference: {metadata.get('file_path', 'Unknown path')}")

        with st.expander("Search logs"):
            for index, chunk in enumerate(chunks, start=1):
                debug = chunk.get("debug", {})
                st.write(
                    {
                        "source": index,
                        "file": chunk["metadata"].get("file_name"),
                        "page": chunk["metadata"].get("page_number"),
                        "semantic_score": debug.get("semantic_score"),
                        "lexical_score": debug.get("lexical_score"),
                        "metadata_score": debug.get("metadata_score"),
                        "combined_score": debug.get("combined_score"),
                        "content_penalty": debug.get("content_penalty"),
                        "dedicated_file_boost": debug.get("dedicated_file_boost"),
                        "company_overview_boost": debug.get("company_overview_boost"),
                        "intent_boost": debug.get("intent_boost"),
                        "intent_penalty": debug.get("intent_penalty"),
                        "intent_matches": debug.get("intent_matches", []),
                        "query_intent": debug.get("query_intent"),
                        "query_entities": debug.get("query_entities", {}),
                        "matched_terms": debug.get("matched_terms", []),
                        "metadata_matches": debug.get("metadata_matches", []),
                    }
                )

        with st.expander("Debug: retrieved chunks"):
            st.json(chunks)


def render_about_page() -> None:
    st.title("About")
    st.write(
        "Policy Genius Search is a local RAG demo for searching insurance policy PDFs. "
        "It extracts text page by page, stores searchable chunks in ChromaDB, and retrieves "
        "the most relevant source text for a user question."
    )
    st.write(
        "The basic demo does not require paid APIs. Ollama is optional. If Ollama is not "
        "installed or not running, the app shows the best matching chunks and citations."
    )
    st.warning(
        "This is not legal, financial, underwriting, or insurance advice. Answers must be "
        "verified against the cited source documents."
    )
    st.info(
        "Demo documents may be synthetic. Do not claim a document is from Penn Mutual unless "
        "the file is actually a public Penn Mutual document and you have verified usage rights."
    )


page_name = render_sidebar()

if page_name == "Documents":
    render_documents_page()
elif page_name == "Search":
    render_search_page()
else:
    render_about_page()
