from __future__ import annotations

import logging
import re

from src.config import DEFAULT_TOP_K
from src.intent_entities import QueryAnalysis, analyze_question
from src.ocr_processing import normalize_ocr_text
from src.vector_store import get_collection, get_embedding_model, index_has_documents


logger = logging.getLogger(__name__)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "does",
    "for",
    "from",
    "has",
    "have",
    "if",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "what",
    "when",
    "with",
    "according",
}

QUERY_EXPANSIONS = {
    "accumulation": ["accumulation whole life"],
    "borrow": ["loan"],
    "borrowing": ["loan"],
    "dividend": ["dividends"],
    "guaranteed": ["guaranteed protection"],
    "take": ["request"],
    "took": ["request"],
    "loan": ["policy loan", "loan balance", "loan interest"],
    "owner": ["policy owner"],
    "protection": ["guaranteed protection"],
    "repay": ["repayment", "repaid", "unpaid"],
    "rider": ["benefit rider"],
    "riders": ["rider", "benefit rider"],
    "options": ["option", "used to"],
    "accelerated": ["accelerated benefit"],
    "ul": ["universal life"],
    "whole": ["whole life"],
    "penn": ["penn mutual", "the penn mutual life insurance company"],
    "mutual": ["penn mutual", "mutual company"],
    "about": ["about the penn mutual"],
    "call": ["phone", "telephone", "customer service"],
    "contact": ["phone", "telephone", "customer service"],
    "customer": ["customer service"],
    "number": ["phone", "telephone", "1-800"],
    "phone": ["telephone", "customer service"],
    "service": ["customer service"],
}

BROAD_TERMS = {
    "company",
    "cover",
    "coverage",
    "claim",
    "claims",
    "document",
    "insurance",
    "policy",
    "source",
}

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

CONTACT_TERMS = {
    "call",
    "contact",
    "customer",
    "number",
    "phone",
    "service",
    "telephone",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    cleaned: list[str] = []
    for token in tokens:
        if token in STOPWORDS or len(token) <= 1:
            continue
        cleaned.append(token)
        if token.endswith("s") and len(token) > 4:
            cleaned.append(token[:-1])
    return cleaned


def _query_terms(question: str) -> list[str]:
    terms = _tokenize(question)
    expanded = list(terms)
    for term in terms:
        expanded.extend(QUERY_EXPANSIONS.get(term, []))
    return list(dict.fromkeys(expanded))


def _is_out_of_scope_question(question: str) -> bool:
    terms = set(_tokenize(question))
    return bool(terms & OUT_OF_SCOPE_TERMS) and not bool(terms & LIFE_INSURANCE_TERMS)


def _lexical_score(question: str, text: str) -> tuple[float, list[str]]:
    terms = _query_terms(question)
    if not terms:
        return 0.0, []

    normalized_text = text.lower()
    matched_terms = []
    for term in terms:
        if " " in term:
            if term in normalized_text:
                matched_terms.append(term)
        elif re.search(rf"\b{re.escape(term)}\b", normalized_text) or _ocr_compact_match(term, normalized_text):
            matched_terms.append(term)
    specific_terms = [term for term in terms if term not in BROAD_TERMS]
    matched_specific_terms = [
        term for term in matched_terms if term not in BROAD_TERMS
    ]

    if specific_terms and not matched_specific_terms:
        return 0.0, matched_terms

    overlap = len(matched_terms) / len(terms)

    if specific_terms:
        specific_overlap = len(matched_specific_terms) / len(specific_terms)
        overlap = (overlap * 0.35) + (specific_overlap * 0.65)

    phrase_bonus = 0.0
    for phrase in ["policy loan", "cash value", "accelerated benefit", "dividend option"]:
        if phrase in question.lower() and phrase in normalized_text:
            phrase_bonus += 0.25
        elif any(word in question.lower() for word in phrase.split()) and phrase in normalized_text:
            phrase_bonus += 0.1

    ngram_bonus = _character_ngram_bonus(question, normalized_text, matched_terms)
    return min(1.0, overlap + phrase_bonus + ngram_bonus), matched_terms


def _ocr_compact_match(term: str, normalized_text: str) -> bool:
    if len(term) < 4:
        return False
    compact_text = re.sub(r"\W+", "", normalized_text)
    compact_term = re.sub(r"\W+", "", term.lower())
    return bool(compact_term and compact_term in compact_text)


def _character_ngram_bonus(question: str, normalized_text: str, matched_terms: list[str]) -> float:
    subject = _definition_subject(question)
    if not subject:
        return 0.0
    subject_compact = re.sub(r"\W+", "", subject.lower())
    text_compact = re.sub(r"\W+", "", normalized_text)
    if not subject_compact or subject_compact not in text_compact:
        return 0.0
    if any(subject_compact == re.sub(r"\W+", "", term.lower()) for term in matched_terms):
        return 0.0
    return 0.18


def _metadata_score(question: str, metadata: dict) -> tuple[float, list[str]]:
    terms = _query_terms(question)
    searchable = " ".join(
        [
            metadata.get("file_name", ""),
            metadata.get("section_title", ""),
            metadata.get("source_title", ""),
            metadata.get("source_subject", ""),
        ]
    ).lower().replace("-", " ")

    matched = []
    for term in terms:
        normalized_term = term.replace("-", " ")
        if " " in normalized_term:
            if normalized_term in searchable:
                matched.append(term)
        elif re.search(rf"\b{re.escape(normalized_term)}\b", searchable):
            matched.append(term)

    specific_terms = [term for term in terms if term not in BROAD_TERMS]
    if not specific_terms:
        return 0.0, matched

    specific_matches = [term for term in matched if term not in BROAD_TERMS]
    return min(1.0, len(specific_matches) / len(specific_terms)), matched


def _definition_subject(question: str) -> str:
    normalized = _question_without_source_reference(question)
    match = re.match(
        r"^(?:what\s+is|what\s+are|who\s+is|tell\s+me\s+about)\s+(.+?)[?.!]*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    return match.group(1).strip()


def _question_without_source_reference(question: str) -> str:
    cleaned = re.sub(
        r"\baccording\s+to\s+.+?\.(?:png|jpg|jpeg|tif|tiff|bmp|pdf)\s*,?\s*",
        "",
        question,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:in|from)\s+.+?\.(?:png|jpg|jpeg|tif|tiff|bmp|pdf)\b\s*,?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _source_subject_score(question: str, chunk: dict) -> tuple[float, float, list[str]]:
    subject = _definition_subject(question)
    if not subject:
        return 0.0, 0.0, []

    metadata = chunk.get("metadata", {})
    text = chunk.get("text", "")
    searchable_source = " ".join(
        [
            metadata.get("file_name", ""),
            metadata.get("source_title", ""),
            metadata.get("source_subject", ""),
            metadata.get("section_title", ""),
        ]
    ).lower().replace("-", " ")
    subject_tokens = [token for token in re.findall(r"[a-z0-9]+", subject.lower()) if token not in STOPWORDS]
    if not subject_tokens:
        return 0.0, 0.0, []

    source_hits = sum(1 for token in subject_tokens if re.search(rf"\b{re.escape(token)}\b", searchable_source))
    text_hits = sum(1 for token in subject_tokens if _ocr_compact_match(token, text.lower()))
    boost = 0.0
    penalty = 0.0
    reasons: list[str] = []

    if source_hits == len(subject_tokens):
        boost += 0.45
        reasons.append("source_subject_exact")
    elif source_hits:
        boost += 0.22
        reasons.append("source_subject_partial")

    if text_hits and not source_hits:
        penalty += 0.18
        reasons.append("incidental_subject_penalty")
    return boost, penalty, reasons


def _is_company_overview_question(question: str) -> bool:
    normalized = question.lower()
    if "penn mutual" not in normalized and "penn" not in normalized:
        return False
    if _is_contact_question(question):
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
    if any(term in normalized for term in product_terms):
        return False

    overview_signals = ["about", "tell me", "who is", "what is", "describe", "overview"]
    return any(signal in normalized for signal in overview_signals)


def _is_contact_question(question: str) -> bool:
    terms = set(_query_terms(question))
    normalized = question.lower()
    contact_phrases = [
        "customer service",
        "phone number",
        "service number",
        "contact number",
        "telephone number",
    ]
    return bool(terms & CONTACT_TERMS) or any(
        phrase in normalized for phrase in contact_phrases
    )


def _company_overview_bonus(text: str) -> float:
    normalized = text.lower()
    bonus = 0.0
    overview_phrases = [
        "for over 175 years",
        "about the penn mutual life insurance company",
        "as a mutual company",
        "as a mutual company with a long track record",
        "long track record of strength and stability",
        "life insurance is what we do",
        "empowered individuals, families and businesses",
        "the penn mutual story",
        "unwavering commitment to mutuality",
    ]
    for phrase in overview_phrases:
        if phrase in normalized:
            bonus += 0.08
    return min(0.35, bonus)


def _footer_penalty(text: str) -> float:
    normalized = text.lower()
    footer_markers = [
        "please contact your field office",
        "please contact your adviser",
        "subject to change",
        "this material is intended to provide an overview",
        "for financial professional use only",
        "to learn more about the penn mutual advantage",
        "s&p 500 index",
        "is a product of s&p dow jones indices",
    ]
    penalty = 0.0
    for marker in footer_markers:
        if marker in normalized:
            penalty += 0.08
    return min(0.3, penalty)


def _garbled_text_penalty(text: str) -> float:
    penalty = 0.0
    if re.search(r"\d+\s+(?:[A-Z]\s+){2,}", text):
        penalty += 0.2
    if re.search(r"(?:\d\s+){3,}\d", text):
        penalty += 0.15
    if re.search(r"(?:[A-Z]\s+){8,}[A-Z]", text):
        penalty += 0.15
    return min(0.35, penalty)


def _content_quality_penalty(chunk: dict) -> float:
    text = chunk.get("text", "")
    metadata = chunk.get("metadata", {})
    page_number = int(metadata.get("page_number") or 0)
    word_count = len(text.split())

    penalty = _footer_penalty(text) + _garbled_text_penalty(text)
    if metadata.get("is_probable_ui"):
        penalty += 0.25
    quality = metadata.get("content_quality_score")
    if quality is not None:
        try:
            penalty += max(0.0, 0.65 - float(quality)) * 0.35
        except (TypeError, ValueError):
            pass
    if metadata.get("region_type") in {"header", "footer", "sidebar", "toc", "noise"}:
        penalty += 0.16
    if page_number == 1 and word_count < 30:
        penalty += 0.22
    if word_count < 12:
        penalty += 0.18
    return min(0.45, penalty)


def _product_file_boost(question: str, file_name: str, text: str) -> float:
    normalized_question = question.lower()
    normalized_text = text.lower()
    boost = 0.0

    product_files = [
        ("accumulation whole life", "accumulation-whole-life", 0.24),
        ("protection whole life ii", "protection-whole-life-ii", 0.24),
        ("versatile choice whole life", "versatile-choice-whole-life", 0.24),
        ("survivorship protection vul", "survivorship-protection-vul", 0.24),
        ("term life", "term-life-advantage", 0.16),
        ("guaranteed protection ul", "guaranteed-protection-ul-riders", 0.2),
    ]
    for phrase, file_marker, value in product_files:
        if phrase in normalized_question and file_marker in file_name:
            boost += value

    exact_rider_phrases = [
        "accelerated death benefit rider",
        "chronic illness accelerated benefit rider",
        "children's term insurance rider",
        "childrens term insurance rider",
        "guaranteed increase option rider",
        "accidental death benefit rider",
        "disability completion benefit rider",
    ]
    if "rider" in normalized_question and "riders" in file_name:
        boost += 0.14
    for phrase in exact_rider_phrases:
        normalized_phrase = phrase.replace("'", "")
        question_without_apostrophes = normalized_question.replace("'", "")
        text_without_apostrophes = normalized_text.replace("'", "")
        if (
            normalized_phrase in question_without_apostrophes
            and normalized_phrase in text_without_apostrophes
        ):
            boost += 0.3

    if "dividend" in normalized_question and "option" in normalized_question:
        if "whole-life" in file_name and "dividend" in normalized_text:
            boost += 0.18
        if "used to" in normalized_text or "choice is yours" in normalized_text:
            boost += 0.12

    if "loan" in normalized_question:
        if "you may take a loan" in normalized_text or "you may borrow up to" in normalized_text:
            boost += 0.3

    return min(0.45, boost)


def _upload_source_boost(metadata: dict) -> float:
    file_path = str(metadata.get("file_path", "")).replace("\\", "/").lower()
    if "/uploads/" in file_path or file_path.endswith("/uploads"):
        return 0.28
    return 0.0


def _scoped_filename(question: str) -> str:
    match = re.search(
        r"(?:^|[\s\"'`(])([A-Za-z0-9][A-Za-z0-9_.() \-]*\.(?:png|jpg|jpeg|tif|tiff|bmp|pdf))",
        question,
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    scoped = match.group(1).strip()
    marker_match = re.search(
        r"(?:according\s+to|from|in)\s+(.+)$",
        scoped,
        flags=re.IGNORECASE,
    )
    if marker_match:
        scoped = marker_match.group(1).strip()
    return re.sub(r"^(?:the\s+)?(?:image|file)\s+", "", scoped, flags=re.IGNORECASE)


def _normalize_filename(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _indexed_file_names() -> list[str]:
    try:
        results = get_collection().get(include=["metadatas"])
    except Exception:
        return []

    names: list[str] = []
    seen: set[str] = set()
    for metadata in results.get("metadatas", []):
        file_name = (metadata or {}).get("file_name", "")
        key = file_name.lower()
        if not file_name or key in seen:
            continue
        seen.add(key)
        names.append(file_name)
    return names


def _requested_indexed_file(question: str, indexed_file_names: list[str]) -> tuple[str, bool]:
    """Return the indexed file named by the question, plus whether a filename was requested."""
    normalized_question = question.lower()
    compact_question = _normalize_filename(question)

    for file_name in indexed_file_names:
        if file_name.lower() in normalized_question or _normalize_filename(file_name) in compact_question:
            return file_name, True

    scoped_file = _scoped_filename(question)
    if not scoped_file:
        return "", False

    scoped_key = _normalize_filename(scoped_file)
    for file_name in indexed_file_names:
        file_key = _normalize_filename(file_name)
        if scoped_key == file_key or scoped_key in file_key or file_key in scoped_key:
            return file_name, True
    return "", True


def _append_file_chunks(chunks: list[dict], file_name: str) -> list[dict]:
    if not file_name:
        return chunks
    existing_ids = {chunk["id"] for chunk in chunks}
    expanded = list(chunks)
    try:
        results = get_collection().get(
            where={"file_name": file_name},
            include=["documents", "metadatas"],
        )
    except Exception:
        return chunks
    for chunk_id, document, metadata in zip(
        results.get("ids", []),
        results.get("documents", []),
        results.get("metadatas", []),
    ):
        if chunk_id in existing_ids:
            continue
        expanded.append(
            {
                "id": chunk_id,
                "text": document,
                "metadata": metadata or {},
                "distance": 1.0,
            }
        )
    return expanded


def _asks_about_upload(question: str) -> bool:
    return "uploaded image" in question.lower() or "uploaded file" in question.lower()


def _contact_info_penalty(question: str, text: str) -> float:
    if not _is_contact_question(question):
        return 0.0
    if re.search(r"\b1?-?800[-\s]?\d{3}[-\s]?\d{4}\b", text.lower()):
        return 0.0
    return 0.85


def _contact_info_boost(question: str, text: str, metadata: dict) -> float:
    if not _is_contact_question(question):
        return 0.0

    searchable = " ".join(
        [
            text,
            metadata.get("file_name", ""),
            metadata.get("section_title", ""),
        ]
    ).lower()
    boost = 0.0

    if "customer service" in searchable:
        boost += 0.35
    if re.search(r"\b1?-?800[-\s]?\d{3}[-\s]?\d{4}\b", searchable):
        boost += 0.55
    if "call" in searchable or "contact" in searchable or "telephone" in searchable:
        boost += 0.18
    if metadata.get("extraction_method") == "ocr":
        boost += 0.15
    boost += _upload_source_boost(metadata)

    return min(0.75, boost)


def _contains_any(normalized_text: str, values: list[str]) -> bool:
    return any(value.lower() in normalized_text for value in values)


def _has_loan_permission_marker(normalized_text: str) -> bool:
    return any(
        marker in normalized_text
        for marker in [
            "you may take a loan",
            "you may borrow up to",
            "may request a policy loan",
            "access your policy cash value through a loan",
            "policy loans are available",
            "loan provision",
        ]
    )


def _has_loan_consequence_marker(normalized_text: str) -> bool:
    return any(
        marker in normalized_text
        for marker in [
            "unpaid",
            "not repaid",
            "lapse",
            "surrender",
            "deducted",
            "loan interest",
            "loan balance",
            "outstanding policy loan",
            "policy debt",
            "indebtedness",
            "terminate",
            "termination",
        ]
    )


def _intent_score_adjustment(
    query_analysis: QueryAnalysis, chunk: dict
) -> tuple[float, float, list[str]]:
    intent = query_analysis.intent
    text = chunk.get("text", "")
    metadata = chunk.get("metadata", {})
    normalized = text.lower()
    entity_types = set((metadata.get("entity_types") or "").split("|"))
    boosts: list[str] = []
    boost = 0.0
    penalty = 0.0

    if intent == "policy_number":
        if "policy_number" in entity_types:
            boost += 0.28
            boosts.append("policy_number_entity")
        if "policy number" in normalized:
            boost += 0.42
            boosts.append("policy_number_phrase")
        if metadata.get("extraction_method") == "ocr":
            boost += 0.2
            boosts.append("ocr_source")
        if "phone_number" in entity_types and "policy_number" not in entity_types:
            penalty += 0.45
            boosts.append("phone_number_penalty")
        if any(term in normalized for term in ["telephone", "customer service", "call our office"]):
            penalty += 0.22
            boosts.append("contact_text_penalty")

    elif intent == "contact_info":
        if "phone_number" in entity_types:
            boost += 0.2
            boosts.append("phone_number_entity")
        if "policy_number" in entity_types and "phone_number" not in entity_types:
            penalty += 0.2
            boosts.append("policy_number_penalty")

    elif intent == "loan_consequence":
        if "loan" in normalized and _has_loan_consequence_marker(normalized):
            boost += 0.55
            boosts.append("loan_consequence_evidence")
        elif "you may take a loan" in normalized or "you may borrow up to" in normalized:
            penalty += 0.28
            boosts.append("generic_loan_permission_penalty")

    elif intent == "loan_permission":
        product_names = query_analysis.entities.get("product_name", [])
        if product_names:
            if _contains_any(normalized, product_names) or any(
                marker in metadata.get("file_name", "").lower()
                for marker in _product_file_markers(" ".join(product_names))
            ):
                boost += 0.3
                boosts.append("product_match")
            else:
                penalty += 0.35
                boosts.append("missing_product_penalty")
        if _has_loan_permission_marker(normalized):
            boost += 0.35
            boosts.append("loan_permission_evidence")

    elif intent == "rider_product_availability":
        product_names = query_analysis.entities.get("product_name", [])
        rider_names = query_analysis.entities.get("rider_name", [])
        has_product = _contains_any(normalized, product_names)
        has_rider = _contains_any(normalized, rider_names)
        if has_product and has_rider:
            boost += 0.65
            boosts.append("product_rider_same_chunk")
        elif has_rider and not has_product:
            penalty += 0.5
            boosts.append("rider_without_product_penalty")

    return boost, penalty, boosts


def _rerank(
    question: str, chunks: list[dict], query_analysis: QueryAnalysis | None = None
) -> list[dict]:
    reranked: list[dict] = []
    query_analysis = query_analysis or analyze_question(question)

    for chunk in chunks:
        distance = float(chunk.get("distance") or 0)
        semantic_score = 1 / (1 + distance)
        metadata = chunk.get("metadata", {})
        scoring_text = metadata.get("normalized_ocr_text") or normalize_ocr_text(
            chunk.get("text", ""),
            metadata.get("source_subject", ""),
        )
        lexical_score, matched_terms = _lexical_score(question, scoring_text)
        metadata_score, metadata_matches = _metadata_score(
            question, metadata
        )
        penalty = _content_quality_penalty(chunk) + _contact_info_penalty(question, scoring_text)
        dedicated_file_boost = 0.0
        company_overview_boost = 0.0
        file_name = chunk.get("metadata", {}).get("file_name", "").lower()
        product_file_boost = _product_file_boost(
            question, file_name, scoring_text
        )
        contact_info_boost = _contact_info_boost(
            question, scoring_text, metadata
        )
        intent_boost, intent_penalty, intent_matches = _intent_score_adjustment(
            query_analysis, {**chunk, "text": scoring_text}
        )
        subject_boost, subject_penalty, subject_matches = _source_subject_score(question, {**chunk, "text": scoring_text})
        upload_boost = 0.0
        if _asks_about_upload(question) or _is_contact_question(question):
            upload_boost = _upload_source_boost(metadata)
        scoped_file = _scoped_filename(question)
        if scoped_file and scoped_file.lower() in file_name:
            upload_boost += 0.5
        if query_analysis.intent == "contact_info" and "customer-service" in file_name:
            dedicated_file_boost = 0.55
        if _asks_for_available_riders(question) and "riders" in file_name:
            dedicated_file_boost = 0.2
        if _is_company_overview_question(question):
            company_overview_boost = _company_overview_bonus(chunk.get("text", ""))
            if "life-product-portfolio" in file_name:
                company_overview_boost += 0.08
            if "client-brochure" in file_name and "for over 175 years" in chunk.get("text", "").lower():
                company_overview_boost += 0.05
            if "term-life-advantage-bulletin" in file_name and re.search(
                r"\d+\s+(?:[A-Z]\s+){2,}", chunk.get("text", "")
            ):
                company_overview_boost -= 0.15

        combined_score = (
            (semantic_score * 0.45)
            + (lexical_score * 0.40)
            + (metadata_score * 0.15)
            + dedicated_file_boost
            + company_overview_boost
            + product_file_boost
            + contact_info_boost
            + intent_boost
            + subject_boost
            + upload_boost
            - penalty
            - intent_penalty
            - subject_penalty
        )
        combined_score = max(0.0, combined_score)

        debug = {
            "semantic_score": round(semantic_score, 4),
            "lexical_score": round(lexical_score, 4),
            "metadata_score": round(metadata_score, 4),
            "combined_score": round(combined_score, 4),
            "content_penalty": round(penalty, 4),
            "dedicated_file_boost": round(dedicated_file_boost, 4),
            "company_overview_boost": round(company_overview_boost, 4),
            "product_file_boost": round(product_file_boost, 4),
            "contact_info_boost": round(contact_info_boost, 4),
            "intent_boost": round(intent_boost, 4),
            "intent_penalty": round(intent_penalty, 4),
            "intent_matches": intent_matches,
            "source_subject_boost": round(subject_boost, 4),
            "source_subject_penalty": round(subject_penalty, 4),
            "source_subject_matches": subject_matches,
            "upload_boost": round(upload_boost, 4),
            "query_intent": query_analysis.intent,
            "query_entities": query_analysis.entities,
            "matched_terms": matched_terms,
            "metadata_matches": metadata_matches,
        }

        reranked.append(
            {
                **chunk,
                "debug": debug,
                "query_analysis": query_analysis.as_dict(),
                "relevance_score": combined_score,
            }
        )

    reranked.sort(key=lambda item: item["relevance_score"], reverse=True)
    logger.info(
        "Retrieved and reranked %s chunks for question=%r. Top=%s",
        len(reranked),
        question,
        [
            {
                "file": chunk["metadata"].get("file_name"),
                "page": chunk["metadata"].get("page_number"),
                "score": round(chunk["relevance_score"], 4),
                "matched_terms": chunk["debug"]["matched_terms"],
            }
            for chunk in reranked[:5]
        ],
    )
    return reranked


def _asks_for_available_riders(question: str) -> bool:
    terms = set(_query_terms(question))
    return "rider" in terms and ("available" in terms or "riders" in terms)


def _expand_rider_document_chunks(question: str, chunks: list[dict]) -> list[dict]:
    if not _asks_for_available_riders(question):
        return chunks

    rider_file = None
    for chunk in chunks[:5]:
        file_name = chunk.get("metadata", {}).get("file_name", "")
        if "riders" in file_name.lower():
            rider_file = file_name
            break

    if not rider_file:
        return chunks

    existing_ids = {chunk["id"] for chunk in chunks}
    expanded = list(chunks)

    try:
        results = get_collection().get(
            where={"file_name": rider_file},
            include=["documents", "metadatas"],
        )
    except Exception:
        return chunks

    for chunk_id, document, metadata in zip(
        results.get("ids", []),
        results.get("documents", []),
        results.get("metadatas", []),
    ):
        if chunk_id in existing_ids:
            continue
        expanded.append(
            {
                "id": chunk_id,
                "text": document,
                "metadata": metadata or {},
                "distance": 1.0,
            }
        )

    return expanded


def _expand_specific_rider_chunks(
    chunks: list[dict], query_analysis: QueryAnalysis, file_name: str = ""
) -> list[dict]:
    rider_names = query_analysis.entities.get("rider_name", [])
    if not rider_names:
        return chunks

    existing_ids = {chunk["id"] for chunk in chunks}
    expanded = list(chunks)
    try:
        if file_name:
            results = get_collection().get(
                where={"file_name": file_name},
                include=["documents", "metadatas"],
            )
        else:
            results = get_collection().get(include=["documents", "metadatas"])
    except Exception:
        return chunks

    for chunk_id, document, metadata in zip(
        results.get("ids", []),
        results.get("documents", []),
        results.get("metadatas", []),
    ):
        if chunk_id in existing_ids:
            continue
        metadata = metadata or {}
        searchable = " ".join(
            [document or "", metadata.get("section_title", "")]
        ).lower().replace("’", "'")
        if not any(rider.lower().replace("’", "'") in searchable for rider in rider_names):
            continue
        expanded.append(
            {
                "id": chunk_id,
                "text": document,
                "metadata": metadata,
                "distance": 1.0,
            }
        )
    return expanded


def _expand_company_overview_chunks(question: str, chunks: list[dict]) -> list[dict]:
    if not _is_company_overview_question(question):
        return chunks

    overview_markers = [
        "as a mutual company with a long track record",
        "for over 175 years",
        "life insurance is what we do",
    ]
    target_files = {
        "penn-mutual-2024-life-product-portfolio.pdf",
        "penn-mutual-accumulation-whole-life-client-brochure.pdf",
    }

    existing_ids = {chunk["id"] for chunk in chunks}
    expanded = list(chunks)

    for file_name in target_files:
        try:
            results = get_collection().get(
                where={"file_name": file_name},
                include=["documents", "metadatas"],
            )
        except Exception:
            continue

        for chunk_id, document, metadata in zip(
            results.get("ids", []),
            results.get("documents", []),
            results.get("metadatas", []),
        ):
            if chunk_id in existing_ids:
                continue
            normalized = (document or "").lower()
            if any(marker in normalized for marker in overview_markers):
                expanded.append(
                    {
                        "id": chunk_id,
                        "text": document,
                        "metadata": metadata or {},
                        "distance": 1.0,
                    }
                )

    return expanded


def _product_file_markers(question: str) -> list[str]:
    normalized = question.lower()
    product_markers = [
        ("accumulation whole life", "penn-mutual-accumulation-whole-life-client-brochure.pdf"),
        ("protection whole life ii", "penn-mutual-protection-whole-life-ii-brochure.pdf"),
        ("versatile choice whole life", "penn-mutual-versatile-choice-whole-life-brochure.pdf"),
        ("survivorship protection vul", "penn-mutual-survivorship-protection-vul-prospectus.pdf"),
        ("guaranteed protection ul", "penn-mutual-guaranteed-protection-ul-riders.pdf"),
        ("term life", "penn-mutual-term-life-advantage-bulletin.pdf"),
        ("convertible term", "penn-mutual-term-life-advantage-bulletin.pdf"),
    ]
    return [file_name for phrase, file_name in product_markers if phrase in normalized]


def _expand_product_specific_chunks(question: str, chunks: list[dict]) -> list[dict]:
    file_names = _product_file_markers(question)
    if not file_names:
        return chunks

    existing_ids = {chunk["id"] for chunk in chunks}
    expanded = list(chunks)

    for file_name in file_names:
        try:
            results = get_collection().get(
                where={"file_name": file_name},
                include=["documents", "metadatas"],
            )
        except Exception:
            continue

        for chunk_id, document, metadata in zip(
            results.get("ids", []),
            results.get("documents", []),
            results.get("metadatas", []),
        ):
            if chunk_id in existing_ids:
                continue
            expanded.append(
                {
                    "id": chunk_id,
                    "text": document,
                    "metadata": metadata or {},
                    "distance": 1.0,
                }
            )

    return expanded


def _expand_targeted_answer_chunks(question: str, chunks: list[dict]) -> list[dict]:
    terms = set(_query_terms(question))
    if "loan" not in terms and not ({"underwriting", "limit"} <= terms):
        return chunks

    existing_ids = {chunk["id"] for chunk in chunks}
    expanded = list(chunks)

    try:
        results = get_collection().get(include=["documents", "metadatas"])
    except Exception:
        return chunks

    if {"underwriting", "limit"} <= terms:
        markers = ["accelerated underwriting limit", "$10m", "$10 million"]
    else:
        markers = [
            "you may take a loan",
            "you may borrow up to",
            "you may repay all or part of a loan",
        ]
    for chunk_id, document, metadata in zip(
        results.get("ids", []),
        results.get("documents", []),
        results.get("metadatas", []),
    ):
        if chunk_id in existing_ids:
            continue
        normalized = (document or "").lower()
        if any(marker in normalized for marker in markers):
            expanded.append(
                {
                    "id": chunk_id,
                    "text": document,
                    "metadata": metadata or {},
                    "distance": 1.0,
                }
            )

    return expanded


def _expand_contact_chunks(question: str, chunks: list[dict]) -> list[dict]:
    if not _is_contact_question(question):
        return chunks

    existing_ids = {chunk["id"] for chunk in chunks}
    expanded = list(chunks)

    try:
        results = get_collection().get(include=["documents", "metadatas"])
    except Exception:
        return chunks

    contact_markers = [
        "customer service",
        "1-800",
        "800-",
        "telephone",
        "call us",
        "call our office",
        "contact us",
    ]
    for chunk_id, document, metadata in zip(
        results.get("ids", []),
        results.get("documents", []),
        results.get("metadatas", []),
    ):
        if chunk_id in existing_ids:
            continue
        normalized = " ".join(
            [
                document or "",
                (metadata or {}).get("file_name", ""),
                (metadata or {}).get("section_title", ""),
            ]
        ).lower()
        if any(marker in normalized for marker in contact_markers):
            expanded.append(
                {
                    "id": chunk_id,
                    "text": document,
                    "metadata": metadata or {},
                    "distance": 1.0,
                }
            )

    return expanded


def _append_collection_matches(chunks: list[dict], predicate) -> list[dict]:
    existing_ids = {chunk["id"] for chunk in chunks}
    expanded = list(chunks)

    try:
        results = get_collection().get(include=["documents", "metadatas"])
    except Exception:
        return chunks

    for chunk_id, document, metadata in zip(
        results.get("ids", []),
        results.get("documents", []),
        results.get("metadatas", []),
    ):
        if chunk_id in existing_ids:
            continue
        metadata = metadata or {}
        if not predicate(document or "", metadata):
            continue
        expanded.append(
            {
                "id": chunk_id,
                "text": document,
                "metadata": metadata,
                "distance": 1.0,
            }
        )
    return expanded


def _expand_policy_number_chunks(chunks: list[dict]) -> list[dict]:
    def has_policy_number_evidence(document: str, metadata: dict) -> bool:
        entity_types = metadata.get("entity_types") or ""
        normalized = document.lower()
        return "policy_number" in entity_types and (
            "policy number" in normalized or metadata.get("extraction_method") == "ocr"
        )

    return _append_collection_matches(chunks, has_policy_number_evidence)


def _expand_loan_consequence_chunks(chunks: list[dict]) -> list[dict]:
    def has_loan_consequence_evidence(document: str, metadata: dict) -> bool:
        normalized = document.lower()
        return "loan" in normalized and _has_loan_consequence_marker(normalized)

    return _append_collection_matches(chunks, has_loan_consequence_evidence)


def _expand_intent_aware_chunks(
    question: str, chunks: list[dict], query_analysis: QueryAnalysis
) -> list[dict]:
    if query_analysis.intent == "policy_number":
        return _expand_policy_number_chunks(chunks)
    if query_analysis.intent == "loan_consequence":
        return _expand_loan_consequence_chunks(chunks)
    return chunks


def _has_product_rider_relationship(chunk: dict, query_analysis: QueryAnalysis) -> bool:
    normalized = chunk.get("text", "").lower()
    product_names = query_analysis.entities.get("product_name", [])
    rider_names = query_analysis.entities.get("rider_name", [])
    return _contains_any(normalized, product_names) and _contains_any(normalized, rider_names)


def _has_policy_number_evidence(chunk: dict) -> bool:
    metadata = chunk.get("metadata", {})
    normalized = chunk.get("text", "").lower()
    entity_types = metadata.get("entity_types") or ""
    return "policy_number" in entity_types and (
        "policy number" in normalized or metadata.get("extraction_method") == "ocr"
    )


def _has_loan_consequence_evidence(chunk: dict) -> bool:
    normalized = chunk.get("text", "").lower()
    return "loan" in normalized and _has_loan_consequence_marker(normalized)


def _filter_intent_results(
    chunks: list[dict], query_analysis: QueryAnalysis
) -> list[dict]:
    if query_analysis.intent == "policy_number":
        filtered = [chunk for chunk in chunks if _has_policy_number_evidence(chunk)]
        return filtered or chunks

    if query_analysis.intent == "contact_info":
        filtered = [
            chunk
            for chunk in chunks
            if "customer service" in chunk.get("text", "").lower()
            or "customer-service" in chunk.get("metadata", {}).get("file_name", "").lower()
        ]
        return filtered or chunks

    if query_analysis.intent == "loan_consequence":
        filtered = [chunk for chunk in chunks if _has_loan_consequence_evidence(chunk)]
        return filtered or chunks

    if query_analysis.intent == "loan_permission" and query_analysis.entities.get("product_name"):
        product_markers = _product_file_markers(
            " ".join(query_analysis.entities["product_name"])
        )
        filtered = [
            chunk
            for chunk in chunks
            if any(
                marker in chunk.get("metadata", {}).get("file_name", "").lower()
                for marker in product_markers
            )
        ]
        return filtered or chunks

    if query_analysis.intent == "rider_product_availability":
        return [
            chunk
            for chunk in chunks
            if _has_product_rider_relationship(chunk, query_analysis)
        ]

    return chunks


def retrieve(question: str, top_k: int = DEFAULT_TOP_K) -> tuple[list[dict], str | None]:
    question = question.strip()
    if not question:
        return [], "Please enter a question."

    query_analysis = analyze_question(question)
    logger.info("Question analysis for %r: %s", question, query_analysis.as_dict())

    if query_analysis.intent == "out_of_scope" or _is_out_of_scope_question(question):
        return [], None

    if not index_has_documents():
        return [], "No vector database was found. Process documents first."

    indexed_file_names = _indexed_file_names()
    requested_file_name, requested_file_was_named = _requested_indexed_file(question, indexed_file_names)
    if requested_file_was_named and not requested_file_name:
        return [], None

    model = get_embedding_model()
    question_embedding = model.encode([question], normalize_embeddings=True).tolist()[0]

    try:
        query_kwargs = {
            "query_embeddings": [question_embedding],
            "n_results": max(top_k * 4, 12),
            "include": ["documents", "metadatas", "distances"],
        }
        if requested_file_name:
            query_kwargs["where"] = {"file_name": requested_file_name}
        results = get_collection().query(
            **query_kwargs,
        )
    except Exception as exc:
        return [], f"Search failed: {exc}"

    retrieved: list[dict] = []
    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
        retrieved.append(
            {
                "id": chunk_id,
                "text": document,
                "metadata": metadata or {},
                "distance": distance,
            }
        )

    initial_reranked = _rerank(question, retrieved, query_analysis)
    if requested_file_name:
        initial_reranked = _append_file_chunks(initial_reranked, requested_file_name)
    expanded = _expand_rider_document_chunks(question, initial_reranked)
    expanded = _expand_specific_rider_chunks(expanded, query_analysis, requested_file_name)
    expanded = _expand_company_overview_chunks(question, expanded)
    expanded = _expand_product_specific_chunks(question, expanded)
    expanded = _expand_targeted_answer_chunks(question, expanded)
    expanded = _expand_contact_chunks(question, expanded)
    expanded = _expand_intent_aware_chunks(question, expanded, query_analysis)
    result_count = max(top_k, 24) if _asks_for_available_riders(question) else top_k
    if requested_file_name:
        result_count = max(result_count, 24)
    if _is_company_overview_question(question):
        result_count = max(top_k, 6)
    if _product_file_markers(question):
        result_count = max(result_count, 8)
    if "loan" in set(_query_terms(question)):
        result_count = max(result_count, 8)
    if _is_contact_question(question):
        result_count = max(result_count, 6)
    if {"underwriting", "limit"} <= set(_query_terms(question)):
        result_count = max(result_count, 8)
    reranked = _rerank(question, expanded, query_analysis)
    filtered = _filter_intent_results(reranked, query_analysis)
    if requested_file_name:
        scoped = [
            chunk
            for chunk in filtered
            if chunk.get("metadata", {}).get("file_name", "").lower() == requested_file_name.lower()
        ]
        filtered = scoped
    elif _asks_about_upload(question):
        upload_chunks = [
            chunk
            for chunk in filtered
            if "/uploads/" in str(chunk.get("metadata", {}).get("file_path", "")).replace("\\", "/").lower()
        ]
        if upload_chunks:
            filtered = upload_chunks
    elif _is_contact_question(question):
        contact_chunks = [
            chunk
            for chunk in filtered
            if "customer service" in chunk.get("text", "").lower()
            or "customer-service" in chunk.get("metadata", {}).get("file_name", "").lower()
        ]
        if contact_chunks:
            filtered = contact_chunks
    return filtered[:result_count], None
