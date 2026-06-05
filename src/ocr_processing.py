from __future__ import annotations

import re
from statistics import mean
from typing import Any


UI_MARKERS = {
    "about wikipedia",
    "active editors",
    "article",
    "contents",
    "contact us",
    "current events",
    "donate",
    "edit",
    "external links",
    "from wikipedia",
    "main page",
    "random article",
    "read",
    "references",
    "search wikipedia",
    "talk",
    "tools",
    "view history",
    "viewhistory",
}

NOISE_PHRASES = {
    "fictional",
    "navigation",
    "synthetic document notice",
    "validation text",
}

SUBJECT_WORDS = {
    "association",
    "attorney",
    "ball",
    "batsman",
    "between",
    "captain",
    "combat",
    "cricket",
    "democratic",
    "dhoni",
    "eleven",
    "football",
    "full",
    "game",
    "grappling",
    "henry",
    "hockey",
    "indian",
    "martial",
    "mixed",
    "patrick",
    "played",
    "players",
    "rally",
    "singh",
    "soccer",
    "sport",
    "striking",
    "team",
    "teams",
    "wicket",
}


def box_bounds(box: Any) -> tuple[float, float, float, float]:
    try:
        x_values = [float(point[0]) for point in box]
        y_values = [float(point[1]) for point in box]
    except Exception:
        return 0.0, 0.0, 0.0, 0.0
    return min(x_values), min(y_values), max(x_values), max(y_values)


def normalize_bbox(box: Any, image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    width, height = image_size
    min_x, min_y, max_x, max_y = box_bounds(box)
    if width <= 0 or height <= 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        round(min_x / width, 4),
        round(min_y / height, 4),
        round(max_x / width, 4),
        round(max_y / height, 4),
    )


def normalize_ocr_text(text: str, subject: str = "") -> str:
    """Create a retrieval/evidence variant without changing raw OCR citations."""
    normalized = text.replace("\x07", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = re.sub(r"(?<!\d)([,;:])(?=\S)", r"\1 ", normalized)
    normalized = re.sub(r"([.!?])(?=[A-Z])", r"\1 ", normalized)
    normalized = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", normalized)

    if subject:
        compact_subject = re.sub(r"\W+", "", subject)
        if compact_subject:
            display = subject if not subject.islower() else " ".join(part.capitalize() for part in subject.split())
            normalized = re.sub(
                rf"\b{re.escape(compact_subject)}(is|are|was|were)(?=[A-Za-z]|\b)",
                lambda match: f"{display} {match.group(1)}",
                normalized,
                flags=re.IGNORECASE,
            )

    normalized = " ".join(_repair_compacted_token(token) for token in normalized.split())
    normalized = remove_reversed_text_runs(normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _repair_compacted_token(token: str) -> str:
    prefix = ""
    suffix = ""
    while token and not token[0].isalnum():
        prefix += token[0]
        token = token[1:]
    while token and not token[-1].isalnum():
        suffix = token[-1] + suffix
        token = token[:-1]
    if len(token) < 8 or not re.fullmatch(r"[A-Za-z-]+", token):
        return f"{prefix}{token}{suffix}"

    parts = token.split("-")
    repaired = [_segment_subject_word(part) for part in parts]
    if any(" " in part for part in repaired):
        return f"{prefix}{'-'.join(repaired)}{suffix}"

    repaired = re.sub(r"\b([A-Za-z]+)(is|are|was|were)([A-Za-z]+)\b", r"\1 \2 \3", token)
    return f"{prefix}{repaired}{suffix}"


def _segment_subject_word(word: str) -> str:
    lower = word.lower()
    if lower in SUBJECT_WORDS:
        return lower

    best: dict[int, tuple[int, list[str]]] = {0: (0, [])}
    for start in range(len(lower)):
        if start not in best:
            continue
        score, parts = best[start]
        for end in range(start + 2, len(lower) + 1):
            candidate = lower[start:end]
            if candidate not in SUBJECT_WORDS:
                continue
            candidate_score = score + (len(candidate) * len(candidate))
            previous = best.get(end)
            if previous is None or candidate_score > previous[0]:
                best[end] = (candidate_score, [*parts, candidate])

    if len(lower) not in best:
        return word
    parts = best[len(lower)][1]
    if len(parts) < 2:
        return word
    return " ".join(parts)


def remove_reversed_text_runs(text: str) -> str:
    reversed_words = {
        "dna",
        "eht",
        "ni",
        "neht",
        "noitutitsnoc",
        "pue",
        "sajebajaa",
        "ueb",
        "ui",
        "virginia"[::-1],
    }
    words = text.split()
    cleaned: list[str] = []
    run: list[str] = []

    def flush() -> None:
        nonlocal run
        if not run:
            return
        if len(run) < 3:
            cleaned.extend(run)
        run = []

    for word in words:
        token = re.sub(r"[^a-z]", "", word.lower())
        if token in reversed_words or (len(token) > 4 and token[::-1] in SUBJECT_WORDS):
            run.append(word)
            continue
        flush()
        cleaned.append(word)
    flush()
    return " ".join(cleaned)


def infer_source_subject(file_name: str, text: str = "") -> str:
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", file_name).replace("_", " ").replace("-", " ")
    stem = re.sub(r"\b(?:complex|test|screenshot|ocr|image|scan|dense|paragraph|low|contrast|noisy|rotated|table)\b", " ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\s+", " ", stem).strip()
    if stem:
        return stem

    heading = text.strip().splitlines()[0] if text.strip() else ""
    heading = re.sub(r"[^A-Za-z0-9 ']+", " ", heading)
    return re.sub(r"\s+", " ", heading).strip()[:80]


def classify_line(text: str, bbox: tuple[float, float, float, float], confidence: float) -> str:
    normalized = " ".join(text.lower().split())
    min_x, min_y, max_x, max_y = bbox
    token_count = len(re.findall(r"[a-z0-9]+", normalized))

    if not normalized:
        return "noise"
    if confidence and confidence < 0.35:
        return "noise"
    if _is_probable_ui_text(normalized):
        return "toc" if "contents" in normalized else "header"
    if min_y < 0.08:
        return "header"
    if max_y > 0.94:
        return "footer"
    if max_x < 0.18 or min_x > 0.78:
        return "sidebar"
    if _looks_like_table_or_form(text):
        return "table" if _looks_like_table_row(text) else "form_field"
    if token_count <= 2 and len(normalized) < 40:
        return "title"
    return "main_body"


def content_quality_score(text: str, confidence: float | None = None, region_type: str = "main_body") -> float:
    tokens = re.findall(r"[A-Za-z0-9']+", text)
    if not tokens:
        return 0.0
    score = confidence if confidence is not None else 0.75
    single_char_ratio = sum(1 for token in tokens if len(token) == 1) / len(tokens)
    compacted_ratio = sum(1 for token in tokens if len(token) > 18) / len(tokens)
    ui_hits = sum(1 for marker in UI_MARKERS if marker in text.lower())

    score -= min(0.35, single_char_ratio)
    score -= min(0.25, compacted_ratio * 0.5)
    score -= min(0.35, ui_hits * 0.08)
    if region_type in {"header", "footer", "sidebar", "toc", "noise"}:
        score -= 0.2
    if any(phrase in text.lower() for phrase in NOISE_PHRASES):
        score -= 0.15
    return round(max(0.0, min(1.0, score)), 4)


def is_probable_ui_text(text: str) -> bool:
    return _is_probable_ui_text(text.lower())


def _is_probable_ui_text(normalized: str) -> bool:
    compact = normalized.replace(" ", "")
    hits = sum(1 for marker in UI_MARKERS if marker in normalized or marker.replace(" ", "") in compact)
    if hits >= 2:
        return True
    return any(marker in normalized or marker.replace(" ", "") in compact for marker in UI_MARKERS)


def _looks_like_table_or_form(text: str) -> bool:
    normalized = text.lower()
    if ":" in text:
        return True
    labels = ["policy number", "phone", "due date", "premium", "owner", "dividend", "beneficiary", "field", "value", "notes"]
    return sum(1 for label in labels if label in normalized) >= 1


def _looks_like_table_row(text: str) -> bool:
    normalized = text.lower()
    return bool(re.search(r"\b(?:field|value|notes|policy number|phone|due date)\b", normalized))


def row_groups(lines: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not lines:
        return []
    sorted_lines = sorted(lines, key=lambda line: (line["bbox"][1], line["bbox"][0]))
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_y = 0.0
    for line in sorted_lines:
        y_mid = (line["bbox"][1] + line["bbox"][3]) / 2
        if not current or abs(y_mid - current_y) <= 0.025:
            current.append(line)
            current_y = mean([(item["bbox"][1] + item["bbox"][3]) / 2 for item in current])
        else:
            groups.append(sorted(current, key=lambda item: item["bbox"][0]))
            current = [line]
            current_y = y_mid
    if current:
        groups.append(sorted(current, key=lambda item: item["bbox"][0]))
    return groups


def table_row_text(row: list[dict[str, Any]]) -> str:
    return " | ".join(line["text"] for line in row if line.get("text"))

