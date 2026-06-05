from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from textwrap import fill

import requests
from PIL import Image, ImageDraw, ImageFont

from src.answer_generator import answer_question
from src.config import PROJECT_ROOT
from src.ocr import ocr_image

WIKIPEDIA_RANDOM_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
WIKIPEDIA_SUMMARY_BY_TITLE_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
WIKIPEDIA_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "PolicyGeniusOCRAudit/1.0 (local testing)"
RANDOM_SEED = 20260528
TARGET_SAMPLES = 20
NOISE_MARKERS = [
    "contents",
    "article",
    "talk",
    "read",
    "edit",
    "view history",
    "tools",
    "language",
    "coordinates",
    "from wikipedia",
    "free encyclopedia",
    "see also",
    "references",
    "external links",
]

SEED_TITLES = [
    "Penn Mutual",
    "Google",
    "Microsoft",
    "Apple Inc.",
    "IBM",
    "Intel",
    "Oracle Corporation",
    "NVIDIA",
    "Amazon (company)",
    "Meta Platforms",
    "Tesla, Inc.",
    "Cisco",
    "Adobe Inc.",
    "Salesforce",
    "PayPal",
    "Uber",
    "Airbnb",
    "Spotify",
    "Netflix",
    "LinkedIn",
    "SpaceX",
    "Boeing",
    "Lockheed Martin",
    "Ford Motor Company",
    "General Motors",
    "Toyota",
    "Honda",
    "Samsung",
    "Sony",
    "Panasonic",
    "Siemens",
    "Volkswagen",
    "BMW",
    "Mercedes-Benz Group",
    "Unilever",
    "Procter & Gamble",
    "Coca-Cola",
    "PepsiCo",
    "McDonald's",
    "Starbucks",
    "Walmart",
    "Target Corporation",
    "Costco",
    "Goldman Sachs",
    "JPMorgan Chase",
    "Bank of America",
    "Citigroup",
    "American Express",
    "Visa Inc.",
    "Mastercard",
    "Pfizer",
    "Johnson & Johnson",
    "Merck & Co.",
    "Novartis",
    "AstraZeneca",
]


@dataclass(frozen=True)
class BenchmarkCase:
    title: str
    question: str
    expected_location: str
    expected_pattern: str
    source_extract: str
    ocr_confidence: float | None
    answer: str
    is_correct: bool
    has_ui_noise: bool
    image_file: str
    engine: str


def _extract_qa_target(title: str, summary: str) -> tuple[str, str, str] | None:
    # Return (question, expected_location, pattern_type)
    candidates = [
        (
            f"Where was {title} founded?",
            r"\b(?:was\s+)?founded in\s+([A-Z][A-Za-z .'\-]+(?:,\s*[A-Z][A-Za-z .'\-]+)?)",
            "founded_in",
        ),
        (
            f"Where is {title} headquartered?",
            r"\b(?:is\s+)?headquartered in\s+([A-Z][A-Za-z .'\-]+(?:,\s*[A-Z][A-Za-z .'\-]+)?)",
            "headquartered_in",
        ),
        (
            f"Where is {title} located?",
            r"\b(?:is\s+)?located in\s+([A-Z][A-Za-z .'\-]+(?:,\s*[A-Z][A-Za-z .'\-]+)?)",
            "located_in",
        ),
    ]
    for question, pattern, pattern_type in candidates:
        match = re.search(pattern, summary)
        if not match:
            continue
        value = re.split(r"(?:\s+in\s+\d{3,4}|[,.;])", match.group(1))[0].strip()
        if len(value) < 3:
            continue
        if re.search(r"\d", value):
            continue
        return question, value, pattern_type
    return None


def _render_wiki_style_image(title: str, body_text: str, output_path: Path, rng: random.Random) -> None:
    width, height = 1900, 1180
    image = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 52)
        nav_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 26)
        body_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 36)
        side_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
    except OSError:
        title_font = ImageFont.load_default()
        nav_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
        side_font = ImageFont.load_default()

    # Header and nav style clutter.
    draw.text((45, 24), title, fill=(0, 0, 0), font=title_font)
    draw.text((45, 98), "Article   Talk", fill=(45, 45, 45), font=nav_font)
    draw.text((760, 98), "Read   Edit   View history   Tools", fill=(45, 45, 45), font=nav_font)
    draw.text((1600, 24), "1 language", fill=(60, 50, 120), font=nav_font)
    draw.text((45, 150), "From Wikipedia, the free encyclopedia", fill=(50, 50, 50), font=nav_font)
    draw.text((45, 206), "Contents", fill=(0, 0, 0), font=side_font)
    draw.text((45, 242), "(Top) Buildings See also References External links", fill=(70, 70, 70), font=side_font)
    draw.text((1220, 150), "Coordinates: 39.9474N 75.1505W", fill=(70, 50, 140), font=nav_font)

    # Body text.
    wrapped = fill(body_text, width=55)
    draw.text((320, 260), wrapped, fill=(0, 0, 0), font=body_font)

    # Right-side pseudo infobox.
    draw.rectangle([(1320, 250), (1860, 1080)], outline=(170, 170, 170), width=2)
    draw.text((1360, 300), title, fill=(0, 0, 0), font=side_font)
    draw.text((1360, 352), "Company type   Mutual", fill=(0, 0, 0), font=side_font)
    draw.text((1360, 396), "Industry   Insurance and Annuities", fill=(0, 0, 0), font=side_font)
    draw.text((1360, 440), "Founded   1847", fill=(0, 0, 0), font=side_font)
    draw.text((1360, 484), "Headquarters   Horsham, Pennsylvania", fill=(0, 0, 0), font=side_font)
    draw.text((1360, 560), "Revenue   $3.7 billion", fill=(0, 0, 0), font=side_font)
    draw.text((1360, 604), "Total assets   $36.7 billion", fill=(80, 60, 140), font=side_font)

    # Random extra clutter near body edge to mimic captured UI fragments.
    clutter = ["Coordinates", "Contents", "References", "External links", "Edit", "Tools", "Read", "Talk"]
    for idx in range(6):
        token = rng.choice(clutter)
        draw.text((1680, 700 + 36 * idx), token, fill=(70, 70, 70), font=side_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _fetch_random_wikipedia_summary() -> dict | None:
    response = requests.get(
        WIKIPEDIA_RANDOM_SUMMARY_URL,
        headers={"User-Agent": USER_AGENT},
        timeout=8,
    )
    if not response.ok:
        return None
    payload = response.json()
    if payload.get("type") != "standard":
        return None
    return payload


def _fetch_search_titles(query: str, offset: int, limit: int = 50) -> list[str]:
    response = requests.get(
        WIKIPEDIA_SEARCH_URL,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(limit),
            "sroffset": str(offset),
            "format": "json",
        },
        headers={"User-Agent": USER_AGENT},
        timeout=8,
    )
    if not response.ok:
        return []
    payload = response.json()
    return [item.get("title", "") for item in payload.get("query", {}).get("search", []) if item.get("title")]


def _fetch_summary_for_title(title: str) -> dict | None:
    safe_title = requests.utils.quote(title, safe="")
    response = requests.get(
        WIKIPEDIA_SUMMARY_BY_TITLE_URL.format(title=safe_title),
        headers={"User-Agent": USER_AGENT},
        timeout=8,
    )
    if not response.ok:
        return None
    payload = response.json()
    if payload.get("type") != "standard":
        return None
    return payload


def _contains_noise(answer: str) -> bool:
    normalized = answer.lower()
    return any(marker in normalized for marker in NOISE_MARKERS)


def _is_correct_answer(answer: str, expected_location: str) -> bool:
    normalized_answer = answer.lower()
    expected_tokens = [token for token in re.findall(r"[a-z]+", expected_location.lower()) if len(token) > 2]
    if not expected_tokens:
        return False
    overlap = sum(1 for token in expected_tokens if token in normalized_answer)
    return overlap >= max(1, int(0.6 * len(expected_tokens)))


def _run_case(
    question: str, title: str, source_extract: str, expected_location: str, expected_pattern: str, image_path: Path
) -> BenchmarkCase:
    with Image.open(image_path) as image:
        ocr_result = ocr_image(image)

    chunk = {
        "id": f"bench-{title[:30]}",
        "text": ocr_result.text,
        "metadata": {
            "file_name": image_path.name,
            "file_path": str(image_path),
            "page_number": 1,
            "chunk_index": 1,
            "extraction_method": "ocr",
            "ocr_engine": ocr_result.engine,
            "ocr_confidence": ocr_result.confidence or 0.0,
        },
        "distance": 0.2,
        "relevance_score": 0.95,
        "debug": {"lexical_score": 0.95, "matched_terms": ["founded", "where"]},
    }
    answer, _ = answer_question(question, [chunk], use_ollama=False)
    return BenchmarkCase(
        title=title,
        question=question,
        expected_location=expected_location,
        expected_pattern=expected_pattern,
        source_extract=source_extract,
        ocr_confidence=ocr_result.confidence,
        answer=answer,
        is_correct=_is_correct_answer(answer, expected_location),
        has_ui_noise=_contains_noise(answer),
        image_file=image_path.name,
        engine=ocr_result.engine,
    )


def main() -> None:
    rng = random.Random(RANDOM_SEED)
    generated_dir = PROJECT_ROOT / "tests" / "fixtures" / "wiki_ocr_benchmark_images"
    generated_dir.mkdir(parents=True, exist_ok=True)
    report_json = PROJECT_ROOT / "tests" / "ocr_wikipedia_benchmark_results.json"

    cases: list[BenchmarkCase] = []
    used_titles: set[str] = set()

    candidate_titles: list[str] = list(SEED_TITLES)
    query_pool = ['"was founded in"', '"headquartered in"', '"located in"']
    for idx, query in enumerate(query_pool):
        candidate_titles.extend(_fetch_search_titles(query, offset=30 * idx, limit=30))
    rng.shuffle(candidate_titles)

    for title_choice in candidate_titles:
        if len(cases) >= TARGET_SAMPLES:
            break
        if title_choice in used_titles:
            continue
        used_titles.add(title_choice)
        payload = _fetch_summary_for_title(title_choice)
        if not payload:
            continue

        title = str(payload.get("title") or "").strip()
        extract = str(payload.get("extract") or "").strip()
        if not title or not extract:
            continue
        qa_target = _extract_qa_target(title, extract)
        if not qa_target:
            continue
        question, expected_location, expected_pattern = qa_target

        image_name = f"wiki_bench_{len(cases)+1:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', title)[:60].strip('_')}.png"
        image_path = generated_dir / image_name
        _render_wiki_style_image(title, extract, image_path, rng)
        cases.append(_run_case(question, title, extract, expected_location, expected_pattern, image_path))
        print(f"Collected case {len(cases)}/{TARGET_SAMPLES}: {title}", flush=True)

    # Add the real user screenshot as an explicit case.
    user_image = PROJECT_ROOT / "data" / "uploads" / "Screenshot 2026-05-28 165740.png"
    if user_image.exists():
        user_case = _run_case(
            question="Where was Penn Mutual founded?",
            title="Penn Mutual",
            source_extract=(
                "The Penn Mutual Life Insurance Company, commonly referred to as Penn Mutual, "
                "was founded in Philadelphia, Pennsylvania, in 1847."
            ),
            expected_location="Philadelphia, Pennsylvania",
            expected_pattern="founded_in",
            image_path=user_image,
        )
        cases.append(user_case)

    payload = {
        "target_samples": TARGET_SAMPLES,
        "attempts": len(used_titles),
        "cases_collected": len(cases),
        "cases": [asdict(case) for case in cases],
    }
    report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote benchmark results to: {report_json}")
    print(f"Cases collected: {len(cases)}")


if __name__ == "__main__":
    main()
