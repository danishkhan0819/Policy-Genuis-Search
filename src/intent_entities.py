from __future__ import annotations

import json
import re
from dataclasses import dataclass


PHONE_PATTERN = re.compile(
    r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"
)
POLICY_NUMBER_PATTERN = re.compile(r"\b[A-Z]{2,4}-?\d{3,}\b", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
MONEY_PATTERN = re.compile(
    r"(?:\$\s?\d[\d,]*(?:\.\d{2})?|\b\d[\d,]*\s?(?:dollars?|usd)\b)",
    re.IGNORECASE,
)
DATE_PATTERN = re.compile(
    r"\b(?:"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|sept|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:,\s*\d{4})?"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}"
    r")\b",
    re.IGNORECASE,
)

PRODUCT_NAMES = [
    "Accumulation Whole Life",
    "Protection Whole Life II",
    "Versatile Choice Whole Life",
    "Survivorship Protection VUL",
    "Guaranteed Protection UL",
    "Protection Non-Convertible Term",
    "Guaranteed Convertible Term",
    "Term Life Advantage",
]

RIDER_NAMES = [
    "Accelerated Death Benefit Rider",
    "Accidental Death Benefit Rider",
    "Additional Insured Term Insurance Rider",
    "Chronic Illness Accelerated Benefit Rider",
    "Children's Term Insurance Rider",
    "Childrens Term Insurance Rider",
    "Disability Completion Benefit Rider",
    "Enhanced Permanent Paid-Up Additions Rider",
    "Flexible Protection Rider",
    "Guaranteed Increase Option Rider",
    "No-Lapse Guarantee Rider",
    "Overloan Protection Rider",
    "Policy Split Option Rider",
    "Supplemental Exchange Rider",
]

OUT_OF_SCOPE_TERMS = {
    "auto",
    "car",
    "cars",
    "fire",
    "home",
    "house",
    "property",
    "vehicle",
    "vehicles",
}

LIFE_INSURANCE_TERMS = {
    "beneficiary",
    "cash",
    "death",
    "dividend",
    "life",
    "loan",
    "policy",
    "premium",
    "rider",
    "term",
    "universal",
    "vul",
    "whole",
}

SPECIFIC_LIFE_INSURANCE_TERMS = LIFE_INSURANCE_TERMS - {"insurance", "policy"}

GENERAL_KNOWLEDGE_TERMS = {
    "capital",
    "city",
    "country",
    "france",
    "geography",
    "president",
    "weather",
}


@dataclass(frozen=True)
class QueryAnalysis:
    intent: str
    entities: dict[str, list[str]]

    def as_dict(self) -> dict:
        return {"intent": self.intent, "entities": self.entities}


def analyze_question(question: str) -> QueryAnalysis:
    """Classify the question and extract local entities before retrieval."""
    entities = extract_entities(question)
    intent = classify_question(question, entities)
    return QueryAnalysis(intent=intent, entities=entities)


def classify_question(question: str, entities: dict[str, list[str]] | None = None) -> str:
    entities = entities or extract_entities(question)
    normalized = question.lower()
    terms = set(re.findall(r"[a-z0-9']+", normalized))

    if terms & GENERAL_KNOWLEDGE_TERMS and not terms & SPECIFIC_LIFE_INSURANCE_TERMS:
        return "out_of_scope"
    if terms & OUT_OF_SCOPE_TERMS and not terms & SPECIFIC_LIFE_INSURANCE_TERMS:
        return "out_of_scope"
    if "policy number" in normalized:
        return "policy_number"
    if _is_contact_question(normalized):
        return "contact_info"
    if "loan" in terms and _has_any(
        normalized,
        ["not repaid", "unpaid", "lapse", "consequence", "what happens if", "if a policy loan"],
    ):
        return "loan_consequence"
    if "loan" in terms and _has_any(
        normalized,
        ["can i", "may i", "can a", "may a", "take", "borrow", "access", "available"],
    ):
        return "loan_permission"
    if entities.get("product_name") and entities.get("rider_name") and _has_any(
        normalized,
        ["include", "included", "available", "come with", "comes with", "offer", "offers"],
    ):
        return "rider_product_availability"
    if "rider" in terms and _has_any(normalized, ["what is", "what does", "describe", "do?"]):
        return "rider_definition"
    if entities.get("product_name") and _has_any(normalized, ["what is", "tell me about", "describe"]):
        return "product_definition"
    if entities.get("product_name") and _has_any(
        normalized,
        ["benefit", "feature", "option", "dividend", "loan", "available"],
    ):
        return "product_feature"
    if _has_any(normalized, ["date", "deadline", "when"]):
        return "date_or_deadline"
    if _has_any(normalized, ["amount", "money", "cost", "premium", "dollar"]) or entities.get("money_amount"):
        return "money_or_amount"
    if _is_company_overview_question(normalized):
        return "company_overview"
    return "general"


def extract_entities(text: str) -> dict[str, list[str]]:
    normalized = text.lower()
    entities = {
        "phone_number": _unique(PHONE_PATTERN.findall(text)),
        "policy_number": _unique(_policy_numbers(text)),
        "date": _unique(match.group(0) for match in DATE_PATTERN.finditer(text)),
        "money_amount": _unique(match.group(0) for match in MONEY_PATTERN.finditer(text)),
        "email": _unique(match.group(0) for match in EMAIL_PATTERN.finditer(text)),
        "product_name": _unique(name for name in PRODUCT_NAMES if name.lower() in normalized),
        "rider_name": _unique(_rider_names(text)),
    }
    return {key: values for key, values in entities.items() if values}


def metadata_for_entities(text: str) -> dict[str, str]:
    entities = extract_entities(text)
    if not entities:
        return {
            "entity_types": "",
            "entities_json": "{}",
        }

    metadata: dict[str, str] = {
        "entity_types": "|".join(sorted(entities)),
        "entities_json": json.dumps(entities, sort_keys=True),
    }
    for entity_type, values in entities.items():
        metadata[f"entity_{entity_type}"] = "|".join(values)
    return metadata


def _policy_numbers(text: str) -> list[str]:
    values: list[str] = []
    for match in POLICY_NUMBER_PATTERN.finditer(text):
        value = match.group(0)
        if PHONE_PATTERN.fullmatch(value):
            continue
        if re.fullmatch(r"\d+", value):
            continue
        values.append(value)
    return values


def _rider_names(text: str) -> list[str]:
    normalized = text.lower()
    known = [name for name in RIDER_NAMES if name.lower() in normalized]
    generic = [
        match.group(0).strip()
        for match in re.finditer(
            r"\b[A-Z][A-Za-z'’]+(?:\s+[A-Z][A-Za-z'’]+){0,5}\s+Rider\b",
            text,
        )
    ]
    return [*known, *generic]


def _is_contact_question(normalized_question: str) -> bool:
    if _has_any(
        normalized_question,
        [
            "customer service",
            "phone number",
            "service number",
            "contact number",
            "telephone number",
        ],
    ):
        return True
    return bool(re.search(r"\b(?:call|contact)\b", normalized_question))


def _is_company_overview_question(normalized_question: str) -> bool:
    if "penn mutual" not in normalized_question and "penn" not in normalized_question:
        return False
    product_terms = [
        "whole life",
        "rider",
        "loan",
        "dividend",
        "underwriting",
        "accumulation",
        "prospectus",
        "universal life",
        "term life",
        "guaranteed protection",
        "cash value",
    ]
    if any(term in normalized_question for term in product_terms):
        return False
    return _has_any(normalized_question, ["about", "tell me", "who is", "what is", "describe", "overview"])


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _unique(values) -> list[str]:
    unique_values: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = " ".join(str(value).strip().split())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        unique_values.append(cleaned)
    return unique_values
