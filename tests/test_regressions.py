from __future__ import annotations

import unittest

from src.answer_generator import _clean_source_sentence, answer_question
from src.answerability import validate_answer
from src.config import NOT_FOUND_MESSAGE
from src.intent_entities import analyze_question, extract_entities
from src.retriever import retrieve
from src.vector_store import get_collection, index_has_documents


def _ask(question: str) -> tuple[str, list[dict]]:
    chunks, error = retrieve(question, top_k=4)
    if error:
        raise AssertionError(error)
    answer, _ = answer_question(question, chunks, use_ollama=False)
    return answer, chunks


def _has_expected_regression_index() -> bool:
    if not index_has_documents():
        return False
    try:
        results = get_collection().get(include=["metadatas"])
    except Exception:
        return False
    indexed_files = {
        (metadata or {}).get("file_name", "")
        for metadata in results.get("metadatas", [])
    }
    required_files = {
        "customer-service-test.png",
        "unique-ocr-phrase-test.png",
        "policy-number-test.png",
        "wit_half_dome_wiki.png",
        "penn-mutual-survivorship-protection-vul-prospectus.pdf",
        "penn-mutual-guaranteed-protection-ul-riders.pdf",
        "penn-mutual-accumulation-whole-life-client-brochure.pdf",
    }
    return required_files <= indexed_files


@unittest.skipUnless(
    _has_expected_regression_index(),
    "Full OCR/PDF regression index is not built. Run `python ingest.py --clear` with all fixtures.",
)
class RagRegressionTests(unittest.TestCase):
    def assert_top_source(self, chunks: list[dict], expected_source: str) -> None:
        self.assertTrue(chunks, f"Expected at least one source chunk for {expected_source}")
        top_source = chunks[0]["metadata"].get("file_name", "")
        self.assertIn(expected_source, top_source)

    def test_customer_service_number_still_answers_from_ocr_upload(self) -> None:
        answer, chunks = _ask("what is Penn mutual customer service number")

        self.assert_top_source(chunks, "customer-service-test.png")
        self.assertIn("1-800-523-0650", answer)

    def test_unique_ocr_phrase_still_answers_from_upload(self) -> None:
        answer, chunks = _ask("What is OCR Policy Test 12345?")

        self.assert_top_source(chunks, "unique-ocr-phrase-test.png")
        self.assertIn("OCR Policy Test 12345", answer)

    def test_wikipedia_screenshot_definition_is_cleaned(self) -> None:
        answer, chunks = _ask("What is Half Dome?")

        self.assert_top_source(chunks, "wit_half_dome_wiki.png")
        self.assertIn("Half Dome is a granite dome", answer)
        self.assertIn("Yosemite National Park, California", answer)
        self.assertNotIn("Notlogged in", answer)
        self.assertNotIn("Search Wikipedia", answer)

    def test_policy_number_question_returns_policy_number_not_phone_number(self) -> None:
        answer, chunks = _ask("What is the policy number in the uploaded image?")

        self.assert_top_source(chunks, "policy-number-test.png")
        self.assertIn("PM-12345", answer)
        self.assertNotIn("1-800-523-0650", answer)

    def test_loan_consequence_requires_consequence_language(self) -> None:
        answer, chunks = _ask("What happens if a policy loan is not repaid?")

        self.assert_top_source(chunks, "penn-mutual-survivorship-protection-vul-prospectus.pdf")
        self.assertRegex(answer.lower(), r"unpaid|loan interest|lapse|lapsing")
        self.assertNotEqual(answer.strip(), "You may take a loan on your Policy.")

    def test_product_rider_relationship_without_evidence_is_not_found(self) -> None:
        answer, chunks = _ask(
            "Does Accumulation Whole Life include the Chronic Illness Accelerated Benefit Rider?"
        )

        self.assertEqual(answer, NOT_FOUND_MESSAGE)
        self.assertEqual(chunks, [])

    def test_rider_definition_still_answers(self) -> None:
        answer, chunks = _ask("What does the Chronic Illness Accelerated Benefit Rider do?")

        self.assert_top_source(chunks, "penn-mutual-guaranteed-protection-ul-riders.pdf")
        self.assertIn("chronic illness", answer.lower())

    def test_product_definition_still_answers(self) -> None:
        answer, chunks = _ask("What is Accumulation Whole Life?")

        self.assert_top_source(chunks, "penn-mutual-accumulation-whole-life-client-brochure.pdf")
        self.assertIn("permanent life insurance product", answer.lower())

    def test_company_overview_still_answers(self) -> None:
        answer, chunks = _ask("Tell me about Penn Mutual.")

        self.assertTrue(chunks)
        self.assertIn("For over 175 years", answer)

    def test_out_of_scope_questions_return_not_found(self) -> None:
        for question in [
            "Does this policy cover auto insurance claims?",
            "What is the capital of France?",
        ]:
            with self.subTest(question=question):
                answer, chunks = _ask(question)
                self.assertEqual(answer, NOT_FOUND_MESSAGE)
                self.assertEqual(chunks, [])


class IntentAndEntityTests(unittest.TestCase):
    def test_phase_one_intents(self) -> None:
        examples = {
            "what is Penn mutual customer service number": "contact_info",
            "what is the policy number in the uploaded image": "policy_number",
            "what happens if a policy loan is not repaid": "loan_consequence",
            "does Accumulation Whole Life include the Chronic Illness Accelerated Benefit Rider": (
                "rider_product_availability"
            ),
            "What is Accumulation Whole Life?": "product_definition",
            "What is the capital of France?": "out_of_scope",
        }

        for question, expected_intent in examples.items():
            with self.subTest(question=question):
                self.assertEqual(analyze_question(question).intent, expected_intent)

    def test_entity_extraction_distinguishes_policy_and_phone_numbers(self) -> None:
        entities = extract_entities(
            "Policy Number PM-12345. Customer service is 1-800-523-0650."
        )

        self.assertEqual(entities["policy_number"], ["PM-12345"])
        self.assertEqual(entities["phone_number"], ["1-800-523-0650"])


class AnswerabilityGateTests(unittest.TestCase):
    def test_policy_number_gate_rejects_phone_number_only(self) -> None:
        analysis = analyze_question("What is the policy number in the uploaded image?")
        result = validate_answer(
            "What is the policy number in the uploaded image?",
            "Call 1-800-523-0650.",
            query_analysis=analysis,
            source_texts=["Telephone transactions may be requested by calling 1-800-523-0650."],
        )

        self.assertFalse(result.answerable)
        self.assertEqual(result.reason, "missing_policy_number_value")

    def test_policy_number_gate_accepts_policy_number(self) -> None:
        analysis = analyze_question("What is the policy number in the uploaded image?")
        result = validate_answer(
            "What is the policy number in the uploaded image?",
            "Policy Number PM-12345.",
            query_analysis=analysis,
            source_texts=["Policy Number PM-12345 Product: Accumulation Whole Life."],
        )

        self.assertTrue(result.answerable)

    def test_loan_consequence_gate_rejects_generic_permission(self) -> None:
        analysis = analyze_question("What happens if a policy loan is not repaid?")
        result = validate_answer(
            "What happens if a policy loan is not repaid?",
            "You may take a loan on your Policy.",
            query_analysis=analysis,
            source_texts=["You may take a loan on your Policy."],
        )

        self.assertFalse(result.answerable)
        self.assertEqual(result.reason, "missing_consequence_language")

    def test_rider_product_gate_requires_relationship_evidence(self) -> None:
        question = "Does Accumulation Whole Life include the Chronic Illness Accelerated Benefit Rider?"
        analysis = analyze_question(question)
        result = validate_answer(
            question,
            "Chronic Illness Accelerated Benefit Rider allows access to a portion of the death benefit.",
            query_analysis=analysis,
            source_texts=[
                "Chronic Illness Accelerated Benefit Rider allows access to a portion of the death benefit."
            ],
        )

        self.assertFalse(result.answerable)
        self.assertEqual(result.reason, "product_and_rider_not_connected_in_source")

    def test_specific_rider_question_rejects_different_rider_evidence(self) -> None:
        question = "What are the issue ages for the Additional Insured Term Insurance Rider?"
        result = validate_answer(
            question,
            "The issue ages are 0-85. (Source 1)",
            source_texts=["Accelerated Death Benefit Rider: Issue Ages: 0-85."],
        )

        self.assertFalse(result.answerable)
        self.assertEqual(result.reason, "requested_rider_missing_from_source")

    def test_numeric_answer_rejects_values_not_in_evidence(self) -> None:
        question = "According to wit_half_dome_wiki.png, what are Half Dome's elevation and prominence?"
        result = validate_answer(
            question,
            "Half Dome has an elevation of 4446 feet and a prominence of 1,360 ft. (Source 1)",
            source_texts=["Elevation 8,846 ft (2,696 m). Prominence 1,360 ft (410 m)."],
        )

        self.assertFalse(result.answerable)
        self.assertIn("unsupported_numeric_claims", result.reason)


class OcrCleanupTests(unittest.TestCase):
    def test_definition_cleanup_is_not_tied_to_half_dome(self) -> None:
        noisy_text = (
            "Search Wikipedia Article Edit Viewhistory Mount Rainier WIKIPEDIA "
            "FromWikipedia,the free encyclopedia Main page Contents "
            "MountRainierisastratovolcanoat theeastern end ofWashington. "
            "Random article It is awell-knownrockformation."
        )

        cleaned = _clean_source_sentence(noisy_text, "What is Mount Rainier?")

        self.assertIn("Mount Rainier is a stratovolcano at the eastern end of Washington.", cleaned)
        self.assertNotIn("Search Wikipedia", cleaned)
        self.assertNotIn("Random article", cleaned)

    def test_location_cleanup_removes_wikipedia_chrome(self) -> None:
        noisy_text = (
            "Penn Mutual 文A 1 language Contents Ap hide Article Viewhistory Talk Read Edit Toolsv "
            "(do1) 39.9474°N 75.1505°W Te FromWikipedia,the freeencyclopedia Coordinates: Buildings "
            "The Penn Mutual Life Insurance Company, commonly Penn Mutual Life Insurance See also "
            "referred to as Penn Mutual, was founded in Philadelphia, Company References Pennsylvania, in 1847."
        )

        cleaned = _clean_source_sentence(noisy_text, "Where was Penn Mutual founded?")

        self.assertIn("founded in Philadelphia", cleaned)
        self.assertIn("Pennsylvania", cleaned)
        self.assertNotIn("Contents", cleaned)
        self.assertNotIn("Article", cleaned)
        self.assertNotIn("Coordinates", cleaned)
        self.assertNotIn("Viewhistory", cleaned)

    def test_who_is_question_handles_misspelled_name_and_ocr_noise(self) -> None:
        noisy_text = (
            "WelcometoW thefreeencyclopedia that 278.030 activeeditors·7.187,8 "
            "From today's featured article Patrick Henry (May 29. 1736 - June 6. 1799) "
            "was an American attorney known for his declaration to the Second Virginia Convention "
            "in 1775: \"Give me liberty or give me death!\" "
            "Back in Virginia, Henry urged independence, and when this was declared, served as governor until "
            "siy uebaq au iun sajebajaa jo asnoh eiuibns au ui uaun pue 'el1 Constitution."
        )

        cleaned = _clean_source_sentence(noisy_text, "who is Patric henry?")

        self.assertIn("Patrick Henry", cleaned)
        self.assertIn("was an American attorney", cleaned)
        self.assertNotIn("WelcometoW", cleaned)
        self.assertNotIn("activeeditors", cleaned)
        self.assertNotIn("featured article", cleaned.lower())

    def test_headquarters_cleanup_removes_wikipedia_chrome(self) -> None:
        noisy_text = (
            "1 language Ford Motor Company ReadEditViewhistoryTools ArticleTalk "
            "From Wikipedia, the free encyclopedia Coordinates:39.9474N75.1505W "
            "Contents (Top) Buildings See also References External links "
            "The Ford Motor Company is an American multinational automobile manufacturer "
            "headquartered in Dearborn, Michigan, United States."
        )

        cleaned = _clean_source_sentence(noisy_text, "Where is Ford Motor Company headquartered?")

        self.assertIn("headquartered in Dearborn, Michigan, United States", cleaned)
        self.assertNotIn("ReadEditViewhistoryTools", cleaned)
        self.assertNotIn("From Wikipedia", cleaned)
        self.assertNotIn("Coordinates", cleaned)


if __name__ == "__main__":
    unittest.main()
