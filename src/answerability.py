from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from src.intent_entities import (
    PHONE_PATTERN,
    POLICY_NUMBER_PATTERN,
    RIDER_NAMES,
    QueryAnalysis,
    analyze_question,
)


logger = logging.getLogger(__name__)

LOAN_PERMISSION_MARKERS = [
    "you may take a loan",
    "may request a policy loan",
    "can access your policy cash value through a loan",
    "access your policy cash value",
    "access your cash value",
    "loan at any time",
    "policy loan account",
    "policy loans are available",
    "loan provision",
    "may borrow",
]

LOAN_CONSEQUENCE_MARKERS = [
    "unpaid",
    "not repaid",
    "lapse",
    "lapsing",
    "surrender",
    "deducted",
    "loan interest",
    "loan balance",
    "outstanding policy loan",
    "policy debt",
    "indebtedness",
    "terminate",
    "termination",
    "reduce",
    "reduction",
]

LOAN_CONSEQUENCE_CONDITION_MARKERS = [
    "unpaid",
    "not repaid",
    "if not",
    "when not",
    "outstanding",
    "loan interest",
]


@dataclass(frozen=True)
class AnswerabilityResult:
    answerable: bool
    reason: str

    def as_dict(self) -> dict:
        return {"answerable": self.answerable, "reason": self.reason}


def validate_answer(
    question: str,
    answer_text: str,
    query_analysis: QueryAnalysis | None = None,
    source_texts: list[str] | None = None,
) -> AnswerabilityResult:
    """Return whether the proposed answer is supported by the sources for this intent."""
    query_analysis = query_analysis or analyze_question(question)
    combined = _combine_text(answer_text, source_texts or [])
    normalized_answer = answer_text.lower()
    normalized_combined = combined.lower()

    if query_analysis.intent == "out_of_scope":
        return AnswerabilityResult(False, "question_is_out_of_scope")

    if not combined.strip():
        return AnswerabilityResult(False, "no_source_text")

    unsupported_numbers = _unsupported_numeric_claims(answer_text, source_texts or [])
    if unsupported_numbers:
        return AnswerabilityResult(False, f"unsupported_numeric_claims:{','.join(unsupported_numbers[:5])}")

    validators = {
        "policy_number": _validate_policy_number,
        "contact_info": _validate_contact_info,
        "loan_consequence": _validate_loan_consequence,
        "loan_permission": _validate_loan_permission,
        "rider_product_availability": _validate_rider_product_availability,
    }
    validator = validators.get(query_analysis.intent)
    if validator:
        result = validator(query_analysis, normalized_answer, normalized_combined)
        if not result.answerable:
            logger.info(
                "Answerability gate rejected answer for intent=%s reason=%s question=%r",
                query_analysis.intent,
                result.reason,
                question,
            )
        return result

    evidence_result = validate_source_evidence(question, source_texts or [], query_analysis)
    if not evidence_result.answerable:
        return evidence_result

    unsupported_terms = _unsupported_answer_terms(answer_text, source_texts or [])
    if unsupported_terms:
        return AnswerabilityResult(False, f"unsupported_answer_terms:{','.join(unsupported_terms[:5])}")

    if _is_yes_no_question(question):
        return _validate_yes_no_answer(query_analysis, normalized_answer, normalized_combined)

    return AnswerabilityResult(True, "no_specific_gate")


def _combine_text(answer_text: str, source_texts: list[str]) -> str:
    return "\n".join(source_texts)


def _strip_citations(text: str) -> str:
    text = re.sub(r"\(Source\s+\d+(?:[^)]*)\)", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bSource\s+\d+\b", " ", text, flags=re.IGNORECASE)
    return text


def _normalize_numeric_text(text: str) -> str:
    text = text.lower()
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\$\s+", "$", text)
    text = re.sub(r"(\d),\s+(\d{3})", r"\1,\2", text)
    text = text.replace(",", "")
    return text


NUMERIC_CLAIM_PATTERN = re.compile(
    r"(?:"
    r"\$\s?\d[\d,]*(?:\.\d{2})?"
    r"|\b\d{1,3}\s?(?:-|to)\s?\d{1,3}\b"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:ft|feet|m|metres?|meters?|yard|yards|years?|year|age|ages|players?|seats?|goals?)\b"
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\s+(?:players?|teams?|seats?|goals?|yards?|years?)\b"
    r"|\b\d+(?:\.\d+)?\s?(?:percent|%)\b"
    r"|\b(?:age|ages|year|years|born|died|elevation|prominence)\s+(?:of\s+)?\d[\d,]*(?:\.\d+)?\b"
    r"|\b(?:1[5-9]\d{2}|20\d{2}|21\d{2})\b"
    r"|\b(?:age|ages|year|years|month|months|day|days|policy form|rider form|form number)\s+[A-Z]{0,5}[-\w]*\d[\w-]*\b"
    r"|\b[A-Z]{2,6}\d{2,}[-A-Z0-9]*\b"
    r"|\b\d{1,4}/\d{1,4}\b"
    r")",
    re.IGNORECASE,
)


def _unsupported_numeric_claims(answer_text: str, source_texts: list[str]) -> list[str]:
    answer = _normalize_numeric_text(_strip_citations(answer_text))
    sources = _normalize_numeric_text("\n".join(source_texts))
    unsupported: list[str] = []

    for match in NUMERIC_CLAIM_PATTERN.finditer(answer):
        value = " ".join(match.group(0).split())
        if not value or value in sources:
            continue
        if value.endswith("%") and f"{value[:-1]} percent" in sources:
            continue
        if value.endswith(" percent") and f"{value[:-8]}%" in sources:
            continue
        unsupported.append(value)

    return list(dict.fromkeys(unsupported))


SOURCE_REFERENCE_PATTERN = re.compile(
    r"\b(?:according\s+to|from|in)\s+[^?.,;]*?\.(?:png|jpg|jpeg|tif|tiff|bmp|pdf)\b",
    re.IGNORECASE,
)

WORD_PATTERN = re.compile(r"[a-z0-9']+")

GROUNDING_STOPWORDS = {
    "a",
    "an",
    "and",
    "answer",
    "about",
    "are",
    "based",
    "be",
    "by",
    "document",
    "documents",
    "does",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "list",
    "listed",
    "only",
    "provided",
    "retrieved",
    "source",
    "sources",
    "text",
    "that",
    "the",
    "this",
    "to",
    "type",
    "types",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}

QUESTION_STOPWORDS = GROUNDING_STOPWORDS | {
    "according",
    "ask",
    "file",
    "image",
    "list",
    "listed",
    "me",
    "of",
    "on",
    "or",
    "png",
    "pdf",
    "jpg",
    "jpeg",
    "type",
    "types",
}

NUMERIC_QUESTION_MARKERS = [
    "age",
    "ages",
    "amount",
    "date",
    "deadline",
    "dollar",
    "dollars",
    "elevation",
    "maximum",
    "minimum",
    "money",
    "number",
    "percent",
    "percentage",
    "phone",
    "prominence",
    "year",
    "years",
]

ROLE_MARKERS = [
    "decision",
    "decisions",
    "enforce",
    "enforces",
    "judge",
    "official",
    "officials",
    "referee",
    "referees",
    "role",
    "umpire",
    "umpires",
]


def validate_source_evidence(
    question: str,
    source_texts: list[str],
    query_analysis: QueryAnalysis | None = None,
) -> AnswerabilityResult:
    """Check that retrieved text directly addresses the question before generation."""
    query_analysis = query_analysis or analyze_question(question)
    combined = "\n".join(source_texts).strip()
    if not combined:
        return AnswerabilityResult(False, "no_source_text")

    normalized_source = combined.lower().replace("’", "'")
    compact_source = re.sub(r"\W+", "", normalized_source)
    normalized_question = SOURCE_REFERENCE_PATTERN.sub(" ", question.lower().replace("’", "'"))

    if _is_broad_summary_question(normalized_question):
        return AnswerabilityResult(True, "summary_source_present")

    requested_riders = _requested_rider_names(question, query_analysis)
    for rider_name in requested_riders:
        rider_key = rider_name.lower().replace("’", "'")
        if rider_key not in normalized_source:
            return AnswerabilityResult(False, "requested_rider_missing_from_source")

    if "umpire" in normalized_question:
        if not any(marker in normalized_source for marker in ROLE_MARKERS):
            return AnswerabilityResult(False, "missing_umpire_role_evidence")

    if _asks_for_numeric_value(normalized_question) and not NUMERIC_CLAIM_PATTERN.search(combined):
        return AnswerabilityResult(False, "missing_numeric_evidence")

    terms = _meaningful_terms(normalized_question, QUESTION_STOPWORDS)
    if not terms:
        return AnswerabilityResult(True, "no_specific_terms")

    matched = [term for term in terms if _term_supported(term, normalized_source, compact_source)]
    required = [term for term in terms if term not in {"policy", "rider", "cricket"}]
    required_matched = [
        term for term in required if _term_supported(term, normalized_source, compact_source)
    ]

    if required and not required_matched:
        return AnswerabilityResult(False, "missing_question_focus_terms")
    if len(matched) / len(terms) < 0.45:
        return AnswerabilityResult(False, "insufficient_question_term_overlap")

    return AnswerabilityResult(True, "direct_evidence_present")


def _requested_rider_names(question: str, query_analysis: QueryAnalysis) -> list[str]:
    normalized = question.lower().replace("’", "'")
    names = list(query_analysis.entities.get("rider_name", []))
    names.extend(name for name in RIDER_NAMES if name.lower().replace("’", "'") in normalized)
    names.extend(
        match.group(0).strip()
        for match in re.finditer(
            r"\b[A-Z][A-Za-z'’]+(?:\s+[A-Z][A-Za-z'’]+){0,6}\s+Rider\b",
            question,
        )
    )
    return list(dict.fromkeys(names))


def _asks_for_numeric_value(normalized_question: str) -> bool:
    if re.search(r"\bhow\s+(?:many|much|old)\b", normalized_question):
        return True
    return any(marker in normalized_question for marker in NUMERIC_QUESTION_MARKERS)


def _is_broad_summary_question(normalized_question: str) -> bool:
    return any(
        marker in normalized_question
        for marker in [
            "what is this document about",
            "summarize",
            "summary",
            "main point",
            "main points",
            "overview",
        ]
    )


def _meaningful_terms(text: str, stopwords: set[str]) -> list[str]:
    text = re.sub(r"\b\S+\.(?:png|jpg|jpeg|tif|tiff|bmp|pdf)\b", " ", text, flags=re.IGNORECASE)
    terms: list[str] = []
    for term in WORD_PATTERN.findall(text.lower()):
        if term in stopwords or len(term) <= 2:
            continue
        terms.append(term)
    return list(dict.fromkeys(terms))


def _term_supported(term: str, normalized_source: str, compact_source: str) -> bool:
    synonym_evidence = {
        "equipment": ["bat", "ball", "wicket", "bails", "stumps"],
        "people": ["players"],
        "person": ["player"],
        "originate": ["first played"],
        "originated": ["first played"],
        "origin": ["first played"],
    }
    if term in synonym_evidence and any(value in normalized_source for value in synonym_evidence[term]):
        return True

    term_key = re.sub(r"\W+", "", term.lower())
    if not term_key:
        return False
    if re.search(rf"\b{re.escape(term.lower())}\b", normalized_source):
        return True
    if len(term_key) >= 4 and term_key in compact_source:
        return True
    if term_key.endswith("s") and len(term_key) > 4 and term_key[:-1] in compact_source:
        return True
    if len(term_key) >= 6 and any(token.startswith(term_key[:6]) for token in WORD_PATTERN.findall(normalized_source)):
        return True
    return False


def _unsupported_answer_terms(answer_text: str, source_texts: list[str]) -> list[str]:
    answer_terms = _meaningful_terms(_strip_citations(answer_text), GROUNDING_STOPWORDS)
    if not answer_terms:
        return []

    normalized_source = "\n".join(source_texts).lower().replace("’", "'")
    compact_source = re.sub(r"\W+", "", normalized_source)
    unsupported = [
        term for term in answer_terms if not _term_supported(term, normalized_source, compact_source)
    ]
    if len(unsupported) < 2:
        return []
    return list(dict.fromkeys(unsupported))


def _contains_any(normalized_text: str, values: list[str]) -> bool:
    return any(value.lower() in normalized_text for value in values)


def _extract_policy_numbers(text: str) -> list[str]:
    values: list[str] = []
    for match in POLICY_NUMBER_PATTERN.finditer(text):
        value = match.group(0)
        if PHONE_PATTERN.fullmatch(value) or re.fullmatch(r"\d+", value):
            continue
        values.append(value)
    return values


def _validate_policy_number(
    query_analysis: QueryAnalysis, normalized_answer: str, normalized_combined: str
) -> AnswerabilityResult:
    policy_numbers = _extract_policy_numbers(normalized_combined)
    if not policy_numbers:
        return AnswerabilityResult(False, "missing_policy_number_value")
    phones = PHONE_PATTERN.findall(normalized_answer)
    if phones and not policy_numbers:
        return AnswerabilityResult(False, "phone_number_instead_of_policy_number")
    return AnswerabilityResult(True, "policy_number_present")


def _validate_contact_info(
    query_analysis: QueryAnalysis, normalized_answer: str, normalized_combined: str
) -> AnswerabilityResult:
    if PHONE_PATTERN.search(normalized_combined) or "customer service" in normalized_combined:
        return AnswerabilityResult(True, "contact_info_present")
    return AnswerabilityResult(False, "missing_contact_information")


def _validate_loan_consequence(
    query_analysis: QueryAnalysis, normalized_answer: str, normalized_combined: str
) -> AnswerabilityResult:
    if "loan" not in normalized_combined:
        return AnswerabilityResult(False, "missing_loan_topic")
    if not any(marker in normalized_combined for marker in LOAN_CONSEQUENCE_MARKERS):
        return AnswerabilityResult(False, "missing_consequence_language")
    if any(
        marker in normalized_combined
        for marker in ["you may take a loan", "you may borrow up to", "may request a policy loan"]
    ) and not any(marker in normalized_combined for marker in LOAN_CONSEQUENCE_MARKERS):
        return AnswerabilityResult(False, "generic_loan_permission_only")
    return AnswerabilityResult(True, "loan_consequence_supported")


def _validate_loan_permission(
    query_analysis: QueryAnalysis, normalized_answer: str, normalized_combined: str
) -> AnswerabilityResult:
    product_names = query_analysis.entities.get("product_name", [])
    if product_names and not _contains_any(normalized_combined, product_names):
        return AnswerabilityResult(False, "missing_product_in_source")
    if not any(marker in normalized_combined for marker in LOAN_PERMISSION_MARKERS):
        return AnswerabilityResult(False, "missing_loan_permission_language")
    return AnswerabilityResult(True, "loan_permission_supported")


def _validate_rider_product_availability(
    query_analysis: QueryAnalysis, normalized_answer: str, normalized_combined: str
) -> AnswerabilityResult:
    product_names = query_analysis.entities.get("product_name", [])
    rider_names = query_analysis.entities.get("rider_name", [])
    if not product_names or not rider_names:
        return AnswerabilityResult(False, "missing_product_or_rider_entity")
    if not (_contains_any(normalized_combined, product_names) and _contains_any(normalized_combined, rider_names)):
        return AnswerabilityResult(False, "product_and_rider_not_connected_in_source")
    inclusion_markers = [
        "included with",
        "included in",
        "automatically included",
        "comes with",
        "come with",
        "available with",
        "available on",
        "offered with",
        "includes the",
        "include the",
    ]
    if not any(marker in normalized_combined for marker in inclusion_markers):
        return AnswerabilityResult(False, "missing_product_rider_relationship")
    if normalized_answer.strip().startswith("yes"):
        return AnswerabilityResult(True, "affirmative_product_rider_relationship")
    return AnswerabilityResult(True, "product_rider_relationship_supported")


def _is_yes_no_question(question: str) -> bool:
    normalized = question.strip().lower()
    return normalized.startswith(("can ", "does ", "do ", "is ", "are ", "may ", "will "))


def _validate_yes_no_answer(
    query_analysis: QueryAnalysis, normalized_answer: str, normalized_combined: str
) -> AnswerabilityResult:
    if not normalized_answer.strip().startswith("yes"):
        return AnswerabilityResult(True, "non_affirmative_answer")
    if query_analysis.intent in {"loan_permission", "rider_product_availability"}:
        return AnswerabilityResult(False, "unsupported_affirmative_answer")
    if "may " in normalized_combined or "can " in normalized_combined:
        return AnswerabilityResult(True, "affirmative_supported_by_permission_language")
    return AnswerabilityResult(False, "unsupported_affirmative_answer")
