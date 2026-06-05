from __future__ import annotations

import argparse

from src.chunker import chunk_pages
from src.config import ensure_directories
from src.pdf_loader import load_all_pages
from src.sample_data import create_synthetic_demo_pdfs
from src.vector_store import add_chunks, clear_index, count_documents


def ingest_documents(clear: bool = False, create_samples: bool = False) -> dict:
    ensure_directories()

    if create_samples:
        created = create_synthetic_demo_pdfs()
    else:
        created = []

    if clear:
        clear_index()

    pages, warnings = load_all_pages()
    chunks = chunk_pages(pages)
    indexed_count = add_chunks(chunks)

    return {
        "sample_files_created": [path.name for path in created],
        "pages_loaded": len(pages),
        "chunks_indexed": indexed_count,
        "total_indexed_chunks": count_documents(),
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs and scanned images for Policy Genius Search.")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear the existing ChromaDB index before indexing documents.",
    )
    parser.add_argument(
        "--create-samples",
        action="store_true",
        help="Create clearly labeled synthetic demo PDFs before indexing.",
    )
    args = parser.parse_args()

    result = ingest_documents(clear=args.clear, create_samples=args.create_samples)

    print("Policy Genius Search ingestion complete.")
    print(f"Sample files created: {len(result['sample_files_created'])}")
    for file_name in result["sample_files_created"]:
        print(f"  - {file_name}")
    print(f"Pages loaded: {result['pages_loaded']}")
    print(f"Chunks indexed this run: {result['chunks_indexed']}")
    print(f"Total indexed chunks: {result['total_indexed_chunks']}")

    if result["warnings"]:
        print("\nWarnings:")
        for warning in result["warnings"]:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()
