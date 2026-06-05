from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
PDF_LIBRARY_DIR = DATA_DIR / "pdf_library"
SYNTHETIC_SAMPLES_DIR = DATA_DIR / "synthetic_samples"
UPLOADS_DIR = DATA_DIR / "uploads"
STORAGE_DIR = PROJECT_ROOT / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"

COLLECTION_NAME = "policy_documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
MAX_UPLOAD_SIZE_MB = 50

NOT_FOUND_MESSAGE = "I could not find this answer in the provided documents."


def ensure_directories() -> None:
    """Create the local folders needed by the app if they do not exist."""
    for directory in [DOCUMENTS_DIR, PDF_LIBRARY_DIR, SYNTHETIC_SAMPLES_DIR, UPLOADS_DIR, CHROMA_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
