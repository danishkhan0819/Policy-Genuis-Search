from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import mean

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.intent_entities import metadata_for_entities
from src.ocr_processing import (
    content_quality_score,
    infer_source_subject,
    is_probable_ui_text,
    normalize_ocr_text,
)
from src.pdf_loader import PageText
from src.utils import stable_id


@dataclass(frozen=True)
class TextChunk:
    id: str
    text: str
    metadata: dict


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if not text.strip():
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")

    sentences = _split_sentences(text)
    if sentences:
        return _pack_sentences(sentences, chunk_size, overlap)

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


def _split_sentences(text: str) -> list[str]:
    """Split extracted PDF text without cutting useful sentences in half."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    sentence_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [part.strip() for part in sentence_parts if part.strip()]


def _pack_sentences(sentences: list[str], chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        candidate = " ".join([*current, sentence]).strip()
        if len(candidate) <= chunk_size or not current:
            current.append(sentence)
            continue

        chunks.append(" ".join(current).strip())

        overlap_text = ""
        overlap_sentences: list[str] = []
        for previous in reversed(current):
            proposed = " ".join([previous, overlap_text]).strip()
            if len(proposed) > overlap:
                break
            overlap_sentences.insert(0, previous)
            overlap_text = proposed

        current = [*overlap_sentences, sentence]

    if current:
        chunks.append(" ".join(current).strip())

    return chunks


def _guess_section_title(chunk_text: str) -> str:
    first_sentence = re.split(r"(?<=[.!?])\s+", chunk_text.strip(), maxsplit=1)[0]
    return first_sentence[:120]


RIDER_HEADING_PATTERN = re.compile(
    r"\b[A-Z][A-Za-z'’]+(?:\s+[A-Z][A-Za-z'’]+){0,6}\s+Rider:",
)


def _split_structured_pdf_sections(text: str) -> list[tuple[str, str]]:
    """Keep rider headings with their own provisions to avoid cross-rider answers."""
    matches = list(RIDER_HEADING_PATTERN.finditer(text))
    if not matches:
        return []

    sections: list[tuple[str, str]] = []
    prefix = text[: matches[0].start()].strip()
    if prefix:
        sections.append((_guess_section_title(prefix), prefix))

    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section_text = text[match.start() : end].strip()
        title = match.group(0).rstrip(":")
        if section_text:
            sections.append((title, section_text))
    return sections


def chunk_pages(pages: list[PageText]) -> list[TextChunk]:
    chunks: list[TextChunk] = []

    for page in pages:
        if page.extraction_method == "ocr" and page.ocr_regions:
            chunks.extend(_chunk_ocr_page(page))
            continue

        structured_sections = _split_structured_pdf_sections(page.text)
        if structured_sections:
            text_parts: list[tuple[str, str]] = []
            for section_title, section_text in structured_sections:
                section_chunks = split_text(section_text)
                text_parts.extend((section_title, chunk_text) for chunk_text in section_chunks)
        else:
            text_parts = [
                (_guess_section_title(chunk_text), chunk_text)
                for chunk_text in split_text(page.text)
            ]

        for chunk_index, (section_title, chunk_text) in enumerate(text_parts, start=1):
            entity_metadata = metadata_for_entities(chunk_text)
            chunk_id = stable_id(
                [
                    page.file_path,
                    page.file_hash,
                    page.page_number,
                    chunk_index,
                    chunk_text,
                ]
            )
            chunks.append(
                TextChunk(
                    id=chunk_id,
                    text=chunk_text,
                    metadata={
                        "file_name": page.file_name,
                        "file_path": page.file_path,
                        "page_number": page.page_number,
                        "chunk_index": chunk_index,
                        "file_hash": page.file_hash,
                        "section_title": section_title,
                        "extraction_method": page.extraction_method,
                        "ocr_engine": page.ocr_engine or "",
                        "ocr_confidence": page.ocr_confidence or 0.0,
                        **entity_metadata,
                    },
                )
            )

    return chunks


def _chunk_ocr_page(page: PageText) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    source_subject = infer_source_subject(page.file_name, page.text)
    source_title = _source_title(page, source_subject)
    regions = _valuable_regions(page.ocr_regions)
    chunk_index = 1

    page_lookup_pairs = _extract_lookup_pairs(normalize_ocr_text(page.text, source_subject))
    for pair in page_lookup_pairs:
        metadata = _ocr_metadata(
            page,
            chunk_index,
            pair,
            pair,
            {
                "region_type": "form_field",
                "content_quality_score": 0.95,
                "ocr_confidence": page.ocr_confidence or 0.0,
                "is_probable_table": True,
            },
            source_title,
            source_subject,
        )
        chunk_id = stable_id([page.file_path, page.file_hash, page.page_number, chunk_index, "lookup", pair])
        chunks.append(TextChunk(id=chunk_id, text=pair, metadata=metadata))
        chunk_index += 1

    for region in regions:
        region_type = str(region.get("region_type") or "main_body")
        region_text = str(region.get("text") or "").strip()
        if not region_text:
            continue

        normalized_text = normalize_ocr_text(region_text, source_subject)
        text_parts = _split_ocr_region(region_text, normalized_text, region_type)
        for chunk_text, normalized_chunk_text in text_parts:
            if not chunk_text.strip():
                continue
            metadata = _ocr_metadata(
                page,
                chunk_index,
                chunk_text,
                normalized_chunk_text,
                region,
                source_title,
                source_subject,
            )
            chunk_id = stable_id(
                [
                    page.file_path,
                    page.file_hash,
                    page.page_number,
                    chunk_index,
                    region_type,
                    chunk_text,
                ]
            )
            chunks.append(TextChunk(id=chunk_id, text=normalized_chunk_text, metadata=metadata))
            chunk_index += 1

    for window_text, window_region in _ocr_adjacent_region_windows(regions):
        normalized_window_text = normalize_ocr_text(window_text, source_subject)
        if not normalized_window_text.strip():
            continue
        metadata = _ocr_metadata(
            page,
            chunk_index,
            window_text,
            normalized_window_text,
            window_region,
            source_title,
            source_subject,
        )
        chunk_id = stable_id(
            [
                page.file_path,
                page.file_hash,
                page.page_number,
                chunk_index,
                "ocr_window",
                normalized_window_text,
            ]
        )
        chunks.append(TextChunk(id=chunk_id, text=normalized_window_text, metadata=metadata))
        chunk_index += 1

    if chunks:
        return chunks

    normalized_text = normalize_ocr_text(page.text, source_subject)
    for fallback_text in split_text(normalized_text):
        metadata = _ocr_metadata(
            page,
            chunk_index,
            fallback_text,
            fallback_text,
            {},
            source_title,
            source_subject,
        )
        chunk_id = stable_id([page.file_path, page.file_hash, page.page_number, chunk_index, fallback_text])
        chunks.append(TextChunk(id=chunk_id, text=fallback_text, metadata=metadata))
        chunk_index += 1
    return chunks


def _valuable_regions(regions: tuple[dict, ...]) -> list[dict]:
    high_value = [
        region
        for region in regions
        if not bool(region.get("is_probable_ui"))
        and str(region.get("region_type")) not in {"header", "footer", "toc", "noise"}
    ]
    if high_value:
        return high_value
    return list(regions)


def _ocr_adjacent_region_windows(regions: list[dict]) -> list[tuple[str, dict]]:
    """Add OCR evidence windows so answers can span adjacent OCR regions."""
    ordered = [
        region
        for region in sorted(regions, key=lambda item: _region_sort_key(item))
        if str(region.get("region_type") or "") not in {"header", "footer", "toc", "noise"}
        and str(region.get("text") or "").strip()
    ]
    windows: list[tuple[str, dict]] = []
    seen: set[str] = set()

    for size in (2, 3):
        for start in range(0, max(0, len(ordered) - size + 1)):
            selected = ordered[start : start + size]
            text = " ".join(str(region.get("text") or "").strip() for region in selected)
            normalized_key = re.sub(r"\s+", " ", text).strip().lower()
            if len(normalized_key) < 80 or normalized_key in seen:
                continue
            seen.add(normalized_key)
            windows.append((text, _merged_ocr_region(selected)))
    return windows


def _region_sort_key(region: dict) -> tuple[float, float]:
    bbox = _parse_region_bbox(region.get("region_bbox"))
    return bbox[1], bbox[0]


def _parse_region_bbox(value) -> tuple[float, float, float, float]:
    if isinstance(value, str):
        parts = value.split(",")
    elif isinstance(value, (list, tuple)):
        parts = value
    else:
        return 0.0, 0.0, 0.0, 0.0
    try:
        parsed = tuple(float(part) for part in parts[:4])
    except (TypeError, ValueError):
        return 0.0, 0.0, 0.0, 0.0
    if len(parsed) != 4:
        return 0.0, 0.0, 0.0, 0.0
    return parsed


def _merged_ocr_region(regions: list[dict]) -> dict:
    boxes = [_parse_region_bbox(region.get("region_bbox")) for region in regions]
    confidences = [float(region.get("ocr_confidence") or 0.0) for region in regions]
    quality_scores = [float(region.get("content_quality_score") or 0.0) for region in regions]
    text = " ".join(str(region.get("text") or "").strip() for region in regions)
    return {
        "text": text,
        "region_type": "ocr_window",
        "region_bbox": (
            round(min(box[0] for box in boxes), 4),
            round(min(box[1] for box in boxes), 4),
            round(max(box[2] for box in boxes), 4),
            round(max(box[3] for box in boxes), 4),
        ),
        "ocr_engine": regions[0].get("ocr_engine", ""),
        "ocr_confidence": mean(confidences) if confidences else 0.0,
        "content_quality_score": min(1.0, (mean(quality_scores) if quality_scores else content_quality_score(text)) + 0.05),
        "is_probable_ui": False,
        "is_probable_table": any(bool(region.get("is_probable_table")) for region in regions),
    }


def _split_ocr_region(raw_text: str, normalized_text: str, region_type: str) -> list[tuple[str, str]]:
    if region_type in {"table", "form_field", "infobox"}:
        pairs = _extract_lookup_pairs(normalized_text)
        if pairs:
            return [(pair, pair) for pair in pairs]
        return [(raw_text, normalized_text)]

    parts = split_text(normalized_text)
    return [(part, part) for part in parts] or [(raw_text, normalized_text)]


def _extract_lookup_pairs(text: str) -> list[str]:
    pairs: list[str] = []
    normalized = " ".join(text.split())
    patterns = [
        (r"\bPolicy Number\b\s*\|?\s*([A-Z]{2,4}-?\d{3,})", "Policy Number"),
        (r"\bPhone\b\s*\|?\s*((?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4})", "Phone"),
        (r"\bDue Date\b\s*\|?\s*((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2}[,.\s]*\d{4})", "Due Date"),
        (r"\bOwner\b\s*\|?\s*([A-Z][A-Za-z ]{2,60})", "Owner"),
        (r"\bDividend option selected:\s*([A-Za-z ]{3,60})", "Dividend Option"),
        (r"\bDividend(?: Option)?\b\s*\|?\s*([A-Za-z ]{3,60})", "Dividend Option"),
        (r"\bPremium\b\s*\|?\s*(\$\s?\d[\d,\s]*(?:\.\d{2})?)", "Premium"),
    ]
    for pattern, label in patterns:
        for match in re.finditer(pattern, normalized, flags=re.IGNORECASE):
            value = " ".join(match.group(1).strip(" |.;,").split())
            pairs.append(f"{label}: {value}")
    if "phone" in normalized.lower():
        for match in re.finditer(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b", normalized):
            pairs.append(f"Phone: {match.group(0).strip()}")
    if pairs:
        return list(dict.fromkeys(pairs))

    if "|" in normalized:
        cells = [cell.strip() for cell in normalized.split("|") if cell.strip()]
        if len(cells) >= 2:
            return [" ".join(cells)]
    return []


def _source_title(page: PageText, source_subject: str) -> str:
    first_line = page.text.strip().splitlines()[0] if page.text.strip() else ""
    first_line = " ".join(first_line.split())[:120]
    return first_line or source_subject or page.file_name


def _ocr_metadata(
    page: PageText,
    chunk_index: int,
    chunk_text: str,
    normalized_chunk_text: str,
    region: dict,
    source_title: str,
    source_subject: str,
) -> dict:
    quality = float(
        region.get("content_quality_score")
        or content_quality_score(
            normalized_chunk_text,
            page.ocr_confidence,
            str(region.get("region_type") or "main_body"),
        )
    )
    entity_metadata = metadata_for_entities(normalized_chunk_text)
    region_type = str(region.get("region_type") or "main_body")
    return {
        "file_name": page.file_name,
        "file_path": page.file_path,
        "page_number": page.page_number,
        "chunk_index": chunk_index,
        "file_hash": page.file_hash,
        "section_title": _guess_section_title(normalized_chunk_text),
        "extraction_method": page.extraction_method,
        "ocr_engine": page.ocr_engine or "",
        "ocr_confidence": float(region.get("ocr_confidence") or page.ocr_confidence or 0.0),
        "region_type": region_type,
        "region_bbox": _metadata_value(region.get("region_bbox") or (0.0, 0.0, 0.0, 0.0)),
        "content_quality_score": quality,
        "is_probable_ui": bool(region.get("is_probable_ui") or is_probable_ui_text(chunk_text)),
        "is_probable_table": bool(region.get("is_probable_table") or region_type == "table"),
        "normalized_ocr_text": normalized_chunk_text,
        "source_title": source_title,
        "source_subject": source_subject,
        "entities": entity_metadata.get("entities_json", "{}"),
        **entity_metadata,
    }


def _metadata_value(value) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(part) for part in value)
    return str(value)
