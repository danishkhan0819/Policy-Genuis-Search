from __future__ import annotations

from io import BytesIO
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz

from src.config import DOCUMENTS_DIR, UPLOADS_DIR, ensure_directories
from src.ocr import OcrUnavailableError, ocr_image
from src.utils import clean_text, file_hash, get_recorded_upload_name

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DOCUMENT_EXTENSIONS = {".pdf", *IMAGE_EXTENSIONS}
MIN_NATIVE_TEXT_LENGTH = 20
PDF_OCR_DPI = 300


@dataclass(frozen=True)
class PageText:
    text: str
    file_name: str
    file_path: str
    page_number: int
    file_hash: str
    extraction_method: str = "pdf_text"
    ocr_engine: str | None = None
    ocr_confidence: float | None = None
    ocr_lines: tuple[dict[str, Any], ...] = ()
    ocr_regions: tuple[dict[str, Any], ...] = ()


def find_pdf_files() -> list[Path]:
    return [path for path in find_document_files() if path.suffix.lower() == ".pdf"]


def find_document_files() -> list[Path]:
    ensure_directories()
    documents: list[Path] = []
    for folder in [DOCUMENTS_DIR, UPLOADS_DIR]:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in DOCUMENT_EXTENSIONS:
                documents.append(path)
    return documents


def extract_document_pages(path: Path) -> tuple[list[PageText], list[str]]:
    if path.suffix.lower() == ".pdf":
        return extract_pdf_pages(path)
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        return extract_image_page(path)
    return [], [f"{path.name} is not a supported document type."]


def extract_pdf_pages(path: Path) -> tuple[list[PageText], list[str]]:
    pages: list[PageText] = []
    warnings: list[str] = []

    try:
        document = fitz.open(path)
    except Exception as exc:
        return [], [f"Could not open {path.name}: {exc}"]

    if document.page_count == 0:
        document.close()
        return [], [f"{path.name} has no pages."]

    hash_value = file_hash(path)
    display_name = get_recorded_upload_name(path) if path.parent == UPLOADS_DIR else path.name

    for index, page in enumerate(document, start=1):
        (
            text,
            extraction_method,
            ocr_engine,
            ocr_confidence,
            ocr_lines,
            ocr_regions,
            warning,
        ) = _extract_pdf_page_text(page)
        if warning:
            warnings.append(f"{path.name}, page {index}: {warning}")

        if not text:
            warnings.append(
                f"{path.name}, page {index} has no extractable text. It may be scanned or unreadable."
            )
            continue

        pages.append(
            PageText(
                text=text,
                file_name=display_name,
                file_path=str(path),
                page_number=index,
                file_hash=hash_value,
                extraction_method=extraction_method,
                ocr_engine=ocr_engine,
                ocr_confidence=ocr_confidence,
                ocr_lines=ocr_lines,
                ocr_regions=ocr_regions,
            )
        )

    document.close()

    if not pages:
        warnings.append(f"{path.name} did not contain any extractable text.")

    return pages, warnings


def extract_image_page(path: Path) -> tuple[list[PageText], list[str]]:
    hash_value = file_hash(path)
    display_name = get_recorded_upload_name(path) if path.parent == UPLOADS_DIR else path.name

    try:
        from PIL import Image

        with Image.open(path) as image:
            result = ocr_image(image)
    except OcrUnavailableError as exc:
        return [], [f"Could not OCR {path.name}: {exc}"]
    except Exception as exc:
        return [], [f"Could not open or OCR {path.name}: {exc}"]

    text = clean_text(result.text)
    if not text:
        return [], [f"OCR found no readable text in {path.name}."]

    return [
        PageText(
            text=text,
            file_name=display_name,
            file_path=str(path),
            page_number=1,
            file_hash=hash_value,
            extraction_method="ocr",
            ocr_engine=result.engine,
            ocr_confidence=result.confidence,
            ocr_lines=result.lines,
            ocr_regions=_public_regions(result.regions),
        )
    ], []


def _public_regions(regions: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
    public_regions: list[dict[str, Any]] = []
    for region in regions:
        public_regions.append(
            {
                key: value
                for key, value in region.items()
                if not key.startswith("_")
            }
        )
    return tuple(public_regions)


def _extract_pdf_page_text(
    page,
) -> tuple[str, str, str | None, float | None, tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], str | None]:
    native_text = clean_text(page.get_text("text"))
    if len(native_text) >= MIN_NATIVE_TEXT_LENGTH:
        return native_text, "pdf_text", None, None, (), (), None

    try:
        image = _render_page_image(page)
        result = ocr_image(image)
    except OcrUnavailableError as exc:
        if native_text:
            return native_text, "pdf_text", None, None, (), (), f"OCR skipped: {exc}"
        return "", "ocr", None, None, (), (), f"OCR unavailable: {exc}"
    except Exception as exc:
        if native_text:
            return native_text, "pdf_text", None, None, (), (), f"OCR failed: {exc}"
        return "", "ocr", None, None, (), (), f"OCR failed: {exc}"

    ocr_text = clean_text(result.text)
    if len(ocr_text) > len(native_text):
        return ocr_text, "ocr", result.engine, result.confidence, result.lines, _public_regions(result.regions), None
    return native_text, "pdf_text", None, None, (), (), None


def _render_page_image(page):
    from PIL import Image

    scale = PDF_OCR_DPI / 72
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return Image.open(BytesIO(pixmap.tobytes("png")))


def load_all_pages() -> tuple[list[PageText], list[str]]:
    all_pages: list[PageText] = []
    warnings: list[str] = []
    seen_hashes: set[str] = set()
    documents = find_document_files()

    if not documents:
        return [], ["No PDF or image files were found in data/documents or data/uploads."]

    for document_path in documents:
        content_hash = file_hash(document_path)
        if content_hash in seen_hashes:
            warnings.append(
                f"Skipped duplicate content for {document_path.name}. "
                "The same document was already processed from another folder."
            )
            continue

        seen_hashes.add(content_hash)
        pages, page_warnings = extract_document_pages(document_path)
        all_pages.extend(pages)
        warnings.extend(page_warnings)

    return all_pages, warnings
