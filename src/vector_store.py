from __future__ import annotations

import gc
import shutil
import time
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from src.chunker import TextChunk
from src import config
from src.config import COLLECTION_NAME, EMBEDDING_MODEL_NAME, ensure_directories

_chroma_client: chromadb.PersistentClient | None = None


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        ensure_directories()
        _chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _chroma_client


def _release_chroma_client() -> None:
    global _chroma_client
    _chroma_client = None
    gc.collect()


def get_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(name=COLLECTION_NAME)


def clear_index() -> None:
    """Clear indexed chunks using Chroma's API instead of deleting locked files."""
    ensure_directories()

    try:
        client = get_chroma_client()
        collection_names = {collection.name for collection in client.list_collections()}
        if COLLECTION_NAME in collection_names:
            client.delete_collection(COLLECTION_NAME)
    except Exception:
        _try_remove_chroma_directory()
    finally:
        _release_chroma_client()


def _try_remove_chroma_directory() -> None:
    """Fallback only when Chroma API clear fails and files are not locked."""
    if not config.CHROMA_DIR.exists():
        return

    for attempt in range(3):
        try:
            shutil.rmtree(config.CHROMA_DIR)
            ensure_directories()
            return
        except PermissionError:
            _release_chroma_client()
            time.sleep(0.5 * (attempt + 1))

    raise PermissionError(
        "Could not clear the vector database because Chroma files are still in use. "
        "Stop Streamlit, run `python ingest.py --clear`, then start Streamlit again."
    )


def index_has_documents() -> bool:
    try:
        return get_collection().count() > 0
    except Exception:
        return False


def count_documents() -> int:
    try:
        return get_collection().count()
    except Exception:
        return 0


def _dedupe_chunks(chunks: list[TextChunk]) -> list[TextChunk]:
    """Keep one chunk per ID so Chroma upsert never sees duplicates in one batch."""
    unique: dict[str, TextChunk] = {}
    for chunk in chunks:
        unique[chunk.id] = chunk
    return list(unique.values())


def add_chunks(chunks: list[TextChunk]) -> int:
    if not chunks:
        return 0

    chunks = _dedupe_chunks(chunks)
    collection = get_collection()
    model = get_embedding_model()
    documents = [chunk.text for chunk in chunks]
    embeddings = model.encode(
        documents, normalize_embeddings=True, show_progress_bar=True
    ).tolist()

    collection.upsert(
        ids=[chunk.id for chunk in chunks],
        documents=documents,
        embeddings=embeddings,
        metadatas=[chunk.metadata for chunk in chunks],
    )

    return len(chunks)
