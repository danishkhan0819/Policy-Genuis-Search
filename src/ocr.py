from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from statistics import mean
from typing import Any

from src.ocr_processing import (
    box_bounds,
    classify_line,
    content_quality_score,
    normalize_bbox,
    row_groups,
    table_row_text,
)


WIKIPEDIA_UI_MARKERS = {
    "article",
    "contents",
    "coordinates",
    "edit",
    "external links",
    "from wikipedia",
    "read",
    "references",
    "talk",
    "tools",
    "view history",
}
MIN_FILTERED_TEXT_LENGTH = 120


@dataclass(frozen=True)
class OcrResult:
    text: str
    engine: str
    confidence: float | None = None
    lines: tuple[dict[str, Any], ...] = ()
    regions: tuple[dict[str, Any], ...] = ()
    image_size: tuple[int, int] | None = None


@dataclass(frozen=True)
class OcrLine:
    y_position: float
    x_position: float
    text: str
    score: float
    box: Any
    normalized_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    width: float = 0.0
    height: float = 0.0
    orientation: str = "horizontal"


class OcrUnavailableError(RuntimeError):
    """Raised when no local OCR engine can be used."""


@lru_cache(maxsize=1)
def _get_rapidocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:
        raise OcrUnavailableError(f"RapidOCR is not installed: {exc}") from exc

    return RapidOCR()


def is_ocr_available() -> bool:
    try:
        _get_rapidocr_engine()
    except OcrUnavailableError:
        return _is_tesseract_available()
    return True


def ocr_image(image: Any) -> OcrResult:
    """Extract text from a PIL image using local, free OCR engines."""
    prepared_image = _prepare_image(image)

    try:
        primary = _ocr_with_rapidocr(prepared_image)
        alternate = _ocr_with_rapidocr(_prepare_legacy_image(image))
        return _merge_ocr_results(primary, alternate)
    except OcrUnavailableError:
        return _ocr_with_tesseract(prepared_image)


def _prepare_image(image: Any) -> Any:
    from PIL import ImageFilter, ImageOps

    prepared = image.convert("RGB")
    prepared = ImageOps.grayscale(prepared)
    prepared = ImageOps.autocontrast(prepared)

    width, height = prepared.size
    if max(width, height) < 1800:
        scale = 1800 / max(width, height)
        prepared = prepared.resize((int(width * scale), int(height * scale)))
    prepared = prepared.filter(ImageFilter.SHARPEN)

    return prepared


def _prepare_legacy_image(image: Any) -> Any:
    from PIL import ImageFilter, ImageOps

    prepared = image.convert("RGB")
    prepared = ImageOps.grayscale(prepared)
    prepared = ImageOps.autocontrast(prepared)
    prepared = prepared.filter(ImageFilter.MedianFilter(size=3))

    width, height = prepared.size
    if max(width, height) < 1200:
        scale = 1200 / max(width, height)
        prepared = prepared.resize((int(width * scale), int(height * scale)))

    return prepared


def _merge_ocr_results(primary: OcrResult, alternate: OcrResult) -> OcrResult:
    if not alternate.text.strip():
        return primary
    if not primary.text.strip():
        return alternate

    seen_lines: set[str] = set()
    merged_lines: list[dict[str, Any]] = []
    for line in [*primary.lines, *alternate.lines]:
        key = re.sub(r"\W+", "", str(line.get("text", "")).lower())
        if not key or key in seen_lines:
            continue
        seen_lines.add(key)
        merged_lines.append(line)

    seen_regions: set[str] = set()
    merged_regions: list[dict[str, Any]] = []
    for region in [*primary.regions, *alternate.regions]:
        key = re.sub(r"\W+", "", str(region.get("text", "")).lower())
        if not key or key in seen_regions:
            continue
        seen_regions.add(key)
        merged_regions.append(region)

    text_parts = []
    seen_text: set[str] = set()
    for text in [primary.text, alternate.text]:
        normalized = re.sub(r"\s+", " ", text).strip()
        key = normalized.lower()
        if not normalized or key in seen_text:
            continue
        seen_text.add(key)
        text_parts.append(normalized)

    confidences = [value for value in [primary.confidence, alternate.confidence] if value is not None]
    return OcrResult(
        text="\n".join(text_parts),
        engine=primary.engine,
        confidence=mean(confidences) if confidences else primary.confidence,
        lines=tuple(merged_lines),
        regions=tuple(merged_regions),
        image_size=primary.image_size or alternate.image_size,
    )


def _ocr_with_rapidocr(image: Any) -> OcrResult:
    try:
        import numpy as np
    except Exception as exc:
        raise OcrUnavailableError(f"NumPy is not installed: {exc}") from exc

    engine = _get_rapidocr_engine()
    result, _ = engine(np.array(image))
    if not result:
        return OcrResult(text="", engine="rapidocr", confidence=None)

    image_size = image.size
    lines: list[OcrLine] = []
    for item in result:
        if len(item) < 3:
            continue
        box, text, score = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        x_position, y_position = _box_position(box)
        min_x, min_y, max_x, max_y = _box_bounds(box)
        lines.append(
            OcrLine(
                y_position=y_position,
                x_position=x_position,
                text=text,
                score=score,
                box=box,
                normalized_bbox=normalize_bbox(box, image_size),
                width=max(0.0, max_x - min_x),
                height=max(0.0, max_y - min_y),
                orientation=_detect_orientation(box),
            )
        )

    regions = _build_regions(lines, image_size, "rapidocr")
    text = _join_ocr_lines(_answer_candidate_lines(lines, regions))
    scores = [line.score for line in lines]
    confidence = mean(scores) if scores else None
    return OcrResult(
        text=text,
        engine="rapidocr",
        confidence=confidence,
        lines=tuple(_line_to_dict(line) for line in lines),
        regions=tuple(regions),
        image_size=image_size,
    )


def _ocr_with_tesseract(image: Any) -> OcrResult:
    try:
        import pytesseract
    except Exception as exc:
        raise OcrUnavailableError(
            "No local OCR engine is available. Install dependencies from requirements.txt."
        ) from exc

    try:
        text = pytesseract.image_to_string(image)
        lines = _tesseract_lines(pytesseract, image)
    except Exception as exc:
        raise OcrUnavailableError(
            "Tesseract OCR is not available. Install RapidOCR dependencies or the Tesseract app."
        ) from exc

    regions = _build_regions(lines, image.size, "tesseract")
    return OcrResult(
        text=text,
        engine="tesseract",
        confidence=mean([line.score for line in lines]) if lines else None,
        lines=tuple(_line_to_dict(line) for line in lines),
        regions=tuple(regions),
        image_size=image.size,
    )


def _is_tesseract_available() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
    except Exception:
        return False
    return True


def _box_position(box: Any) -> tuple[float, float]:
    try:
        x_values = [float(point[0]) for point in box]
        y_values = [float(point[1]) for point in box]
    except Exception:
        return 0.0, 0.0
    return min(x_values), min(y_values)


def _detect_orientation(box: Any) -> str:
    min_x, min_y, max_x, max_y = box_bounds(box)
    width = max_x - min_x
    height = max_y - min_y
    if height > width * 1.4:
        return "vertical"
    return "horizontal"


def _join_ocr_lines(lines: list[OcrLine]) -> str:
    sorted_lines = sorted(lines, key=lambda line: (line.y_position, line.x_position))
    return "\n".join(line.text for line in sorted_lines)


def _layout_filtered_lines(lines: list[OcrLine], image_size: tuple[int, int]) -> list[OcrLine]:
    if not lines:
        return lines

    full_text = _join_ocr_lines(lines)
    if not _looks_like_wikipedia_screenshot(full_text):
        return lines

    width, height = image_size
    filtered = [
        line
        for line in lines
        if _is_probable_article_body_line(line, width=width, height=height)
    ]
    filtered_text = _join_ocr_lines(filtered)

    # Some screenshots may contain the only useful value in an infobox. Keep the
    # original OCR if the layout heuristic strips too much readable content.
    if len(filtered_text) < MIN_FILTERED_TEXT_LENGTH:
        return lines
    if len(filtered_text) < len(full_text) * 0.25:
        return lines

    return filtered


def _looks_like_wikipedia_screenshot(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    if "wikipedia" in normalized or "free encyclopedia" in normalized:
        return True
    marker_hits = sum(1 for marker in WIKIPEDIA_UI_MARKERS if marker in normalized)
    return marker_hits >= 4


def _is_probable_article_body_line(line: OcrLine, width: int, height: int) -> bool:
    min_x, min_y, max_x, max_y = _box_bounds(line.box)
    if width <= 0 or height <= 0:
        return True

    x_center = ((min_x + max_x) / 2) / width
    y_center = ((min_y + max_y) / 2) / height
    text = " ".join(line.text.lower().split())

    if y_center < 0.16:
        return False
    if x_center < 0.16:
        return False
    if x_center > 0.74:
        return False
    if _is_wikipedia_ui_line(text):
        return False
    return True


def _is_wikipedia_ui_line(normalized_text: str) -> bool:
    compact = normalized_text.replace(" ", "")
    ui_patterns = [
        "article",
        "contents",
        "coordinates",
        "external links",
        "from wikipedia",
        "fromwikipedia",
        "free encyclopedia",
        "read edit",
        "readedit",
        "references",
        "talk",
        "view history",
        "viewhistory",
    ]
    return any(pattern in normalized_text or pattern.replace(" ", "") in compact for pattern in ui_patterns)


def _box_bounds(box: Any) -> tuple[float, float, float, float]:
    return box_bounds(box)


def _line_to_dict(line: OcrLine) -> dict[str, Any]:
    min_x, min_y, max_x, max_y = _box_bounds(line.box)
    return {
        "text": line.text,
        "confidence": line.score,
        "box": line.box,
        "bbox": line.normalized_bbox,
        "x": line.normalized_bbox[0],
        "y": line.normalized_bbox[1],
        "width": round(max_x - min_x, 4),
        "height": round(max_y - min_y, 4),
        "orientation": line.orientation,
    }


def _answer_candidate_lines(lines: list[OcrLine], regions: list[dict[str, Any]]) -> list[OcrLine]:
    if not lines:
        return []
    line_ids = {
        id(line)
        for region in regions
        if region["region_type"] not in {"header", "footer", "toc", "noise"}
        for line in region.get("_source_lines", [])
    }
    candidates = [line for line in lines if id(line) in line_ids]
    if len(_join_ocr_lines(candidates)) < MIN_FILTERED_TEXT_LENGTH:
        return lines
    return candidates


def _build_regions(lines: list[OcrLine], image_size: tuple[int, int], engine: str) -> list[dict[str, Any]]:
    if not lines:
        return []

    line_dicts = [_line_to_dict(line) | {"_source": line} for line in lines]
    classified: dict[str, list[dict[str, Any]]] = {}
    for line_dict in line_dicts:
        region_type = classify_line(
            line_dict["text"],
            line_dict["bbox"],
            float(line_dict.get("confidence") or 0),
        )
        classified.setdefault(region_type, []).append(line_dict)

    regions: list[dict[str, Any]] = []
    for region_type, items in classified.items():
        if region_type in {"table", "form_field"}:
            for row_index, row in enumerate(row_groups(items), start=1):
                regions.append(
                    _region_from_line_dicts(
                        row,
                        region_type,
                        engine,
                        image_size,
                        row_index=row_index,
                    )
                )
        else:
            regions.extend(_flow_regions(items, region_type, engine, image_size))

    regions.sort(key=lambda region: (region["region_bbox"][1], region["region_bbox"][0]))
    return regions


def _flow_regions(
    items: list[dict[str, Any]],
    region_type: str,
    engine: str,
    image_size: tuple[int, int],
) -> list[dict[str, Any]]:
    sorted_items = sorted(items, key=lambda item: (item["bbox"][1], item["bbox"][0]))
    if not sorted_items:
        return []

    regions: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    previous_bottom = 0.0
    for item in sorted_items:
        top = item["bbox"][1]
        if current and top - previous_bottom > 0.045:
            regions.append(_region_from_line_dicts(current, region_type, engine, image_size))
            current = []
        current.append(item)
        previous_bottom = max(previous_bottom, item["bbox"][3])
    if current:
        regions.append(_region_from_line_dicts(current, region_type, engine, image_size))
    return regions


def _region_from_line_dicts(
    items: list[dict[str, Any]],
    region_type: str,
    engine: str,
    image_size: tuple[int, int],
    row_index: int | None = None,
) -> dict[str, Any]:
    if region_type in {"table", "form_field"}:
        text = table_row_text(items)
    else:
        text = "\n".join(item["text"] for item in sorted(items, key=lambda item: (item["bbox"][1], item["bbox"][0])))

    confidences = [float(item.get("confidence") or 0) for item in items if item.get("confidence") is not None]
    confidence = mean(confidences) if confidences else None
    min_x = min(item["bbox"][0] for item in items)
    min_y = min(item["bbox"][1] for item in items)
    max_x = max(item["bbox"][2] for item in items)
    max_y = max(item["bbox"][3] for item in items)
    source_lines = [item["_source"] for item in items if "_source" in item]

    region = {
        "text": text,
        "region_type": region_type,
        "region_bbox": (round(min_x, 4), round(min_y, 4), round(max_x, 4), round(max_y, 4)),
        "ocr_engine": engine,
        "ocr_confidence": confidence or 0.0,
        "content_quality_score": content_quality_score(text, confidence, region_type),
        "is_probable_ui": region_type in {"header", "footer", "sidebar", "toc", "noise"},
        "is_probable_table": region_type == "table",
        "image_width": image_size[0],
        "image_height": image_size[1],
        "line_count": len(items),
        "_source_lines": source_lines,
    }
    if row_index is not None:
        region["row_index"] = row_index
    return region


def _tesseract_lines(pytesseract: Any, image: Any) -> list[OcrLine]:
    try:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except Exception:
        return []

    grouped: dict[tuple[int, int, int], list[int]] = {}
    for index, text in enumerate(data.get("text", [])):
        if not str(text).strip():
            continue
        key = (
            int(data.get("block_num", [0])[index]),
            int(data.get("par_num", [0])[index]),
            int(data.get("line_num", [0])[index]),
        )
        grouped.setdefault(key, []).append(index)

    lines: list[OcrLine] = []
    for indexes in grouped.values():
        words = [str(data["text"][index]).strip() for index in indexes if str(data["text"][index]).strip()]
        if not words:
            continue
        left = min(float(data["left"][index]) for index in indexes)
        top = min(float(data["top"][index]) for index in indexes)
        right = max(float(data["left"][index] + data["width"][index]) for index in indexes)
        bottom = max(float(data["top"][index] + data["height"][index]) for index in indexes)
        confidences = [
            float(data["conf"][index])
            for index in indexes
            if str(data["conf"][index]).replace(".", "", 1).lstrip("-").isdigit() and float(data["conf"][index]) >= 0
        ]
        score = (mean(confidences) / 100) if confidences else 0.0
        box = [(left, top), (right, top), (right, bottom), (left, bottom)]
        lines.append(
            OcrLine(
                y_position=top,
                x_position=left,
                text=" ".join(words),
                score=score,
                box=box,
                normalized_bbox=normalize_bbox(box, image.size),
                width=right - left,
                height=bottom - top,
                orientation=_detect_orientation(box),
            )
        )
    return lines
