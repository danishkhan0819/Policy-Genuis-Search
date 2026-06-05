from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import fitz

from src import config
from src.answer_generator import answer_question
from src.chunker import chunk_pages
from src.config import NOT_FOUND_MESSAGE, PDF_LIBRARY_DIR
from src.pdf_loader import extract_pdf_pages
from src.retriever import retrieve
from src import vector_store
from src.vector_store import add_chunks, clear_index


def _build_index(paths: list[Path]) -> None:
    clear_index()
    vector_store._release_chroma_client()
    chunks = []
    for path in paths:
        pages, warnings = extract_pdf_pages(path)
        if warnings:
            raise AssertionError(f"Unexpected warnings for {path.name}: {warnings}")
        chunks.extend(chunk_pages(pages))
    add_chunks(chunks)


def _ask(question: str, top_k: int = 4) -> tuple[str, list[dict]]:
    chunks, error = retrieve(question, top_k=top_k)
    if error:
        raise AssertionError(error)
    answer, _ = answer_question(question, chunks, use_ollama=False)
    return answer, chunks


class PdfRagReportRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rider_pdf = PDF_LIBRARY_DIR / "penn-mutual-guaranteed-protection-ul-riders.pdf"
        cls._original_chroma_dir = config.CHROMA_DIR
        cls._temp_chroma_dir = Path(tempfile.mkdtemp(prefix="policy-genius-report-tests-"))
        config.CHROMA_DIR = cls._temp_chroma_dir
        vector_store._release_chroma_client()

    @classmethod
    def tearDownClass(cls) -> None:
        vector_store._release_chroma_client()
        config.CHROMA_DIR = cls._original_chroma_dir
        shutil.rmtree(cls._temp_chroma_dir, ignore_errors=True)

    def setUp(self) -> None:
        _build_index([self.rider_pdf])

    def test_pdf_03_additional_insured_issue_ages(self) -> None:
        answer, chunks = _ask(
            "According to penn-mutual-guaranteed-protection-ul-riders.pdf, "
            "what are the issue ages for the Additional Insured Term Insurance Rider?"
        )
        self.assertIn("18-70", answer)
        self.assertIn("penn-mutual-guaranteed-protection-ul-riders.pdf", answer)
        self.assertEqual(chunks[0]["metadata"]["file_name"], self.rider_pdf.name)

    def test_pdf_04_accidental_death_limitations(self) -> None:
        answer, _ = _ask("What are the Accidental Death Benefit Rider limitations for ages 0-25 and 26-60?")
        self.assertIn("$50,000 or twice the policy coverage", answer)
        self.assertIn("$250,000 or twice the policy coverage", answer)

    def test_pdf_05_accelerated_death_minimum_and_maximum(self) -> None:
        answer, _ = _ask("What are the minimum and maximum amounts for the Accelerated Death Benefit Rider?")
        self.assertIn("$10,000", answer)
        self.assertIn("$250,000 or 50 percent", answer)
        self.assertNotIn("$5,000", answer)

    def test_pdf_06_business_owned_policy_rider(self) -> None:
        answer, _ = _ask("Which rider is automatically included with business-owned policies?")
        self.assertIn("Supplemental Exchange Rider", answer)

    def test_pdf_07_multifact_rider_amounts(self) -> None:
        answer, _ = _ask(
            "What is the maximum amount accessed under the Accelerated Death Benefit Rider "
            "and the minimum additional benefit under the Accidental Death Benefit Rider?"
        )
        self.assertIn("$250,000 or 50 percent", answer)
        self.assertIn("$5,000", answer)
        self.assertNotIn("unlimited", answer.lower())
        self.assertNotIn("$100,000", answer)

    def test_pdf_08_complete_rider_list(self) -> None:
        answer, _ = _ask("What riders are available?", top_k=8)
        for rider_name in [
            "Accelerated Death Benefit Rider",
            "Accidental Death Benefit Rider",
            "Additional Insured Term Insurance Rider",
            "Children’s Term Insurance Rider",
            "Chronic Illness Accelerated Benefit Rider",
            "Disability Completion Benefit Rider",
            "Guaranteed Increase Option Rider",
            "Supplemental Exchange Rider",
        ]:
            self.assertIn(rider_name, answer)

    def test_pdf_11_named_non_indexed_pdf_refuses(self) -> None:
        answer, chunks = _ask("According to penn-mutual-term-life-advantage-bulletin.pdf, what riders are available?")
        self.assertEqual(answer, NOT_FOUND_MESSAGE)
        self.assertEqual(chunks, [])


class PdfLibraryCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._original_chroma_dir = config.CHROMA_DIR
        cls._temp_chroma_dir = Path(tempfile.mkdtemp(prefix="policy-genius-pdf-tests-"))
        config.CHROMA_DIR = cls._temp_chroma_dir
        vector_store._release_chroma_client()

    @classmethod
    def tearDownClass(cls) -> None:
        vector_store._release_chroma_client()
        config.CHROMA_DIR = cls._original_chroma_dir
        shutil.rmtree(cls._temp_chroma_dir, ignore_errors=True)

    QUESTIONS = {
        "penn-mutual-2024-life-product-portfolio.pdf": [
            ("Tell me about Penn Mutual.", "mutual company"),
            ("What does Penn Mutual say about financial strength?", "financial strength"),
            ("What does Penn Mutual say about mutuality?", "mutuality"),
        ],
        "penn-mutual-accumulation-whole-life-client-brochure.pdf": [
            ("What is Accumulation Whole Life?", "permanent life insurance product"),
            ("Can you access cash value from Accumulation Whole Life?", "cash value"),
            ("What dividends are Accumulation Whole Life policyholders eligible to receive?", "annual dividends"),
        ],
        "penn-mutual-guaranteed-protection-ul-riders.pdf": [
            ("What are the issue ages for the Additional Insured Term Insurance Rider?", "18-70"),
            ("Which rider is automatically included with business-owned policies?", "Supplemental Exchange Rider"),
            ("What riders are available?", "Guaranteed Increase Option Rider"),
        ],
        "penn-mutual-protection-whole-life-ii-brochure.pdf": [
            ("What is Protection Whole Life II?", "whole life insurance policy"),
            ("What dividends are Protection Whole Life II policyholders eligible to receive?", "annual dividends"),
            ("Can the policy owner access cash value?", "cash value"),
        ],
        "penn-mutual-survivorship-protection-vul-prospectus.pdf": [
            ("What is the Survivorship Protection VUL policy?", "death benefit upon the death of the second"),
            ("What phone number appears in the prospectus?", "800-523-0650"),
            ("What are the Policy Loan risks?", "loan"),
        ],
        "penn-mutual-term-life-advantage-bulletin.pdf": [
            ("What phone number is listed for Penn Mutual Life Sales Desk?", "800-818-8184"),
            ("What does Guaranteed Convertible Term provide?", "convert"),
            ("What are the two term products in Term Life Advantage?", "Guaranteed Convertible Term"),
        ],
        "penn-mutual-versatile-choice-whole-life-brochure.pdf": [
            ("What is Versatile Choice Whole Life?", "Versatile Choice Whole Life"),
            ("Can you access policy cash value through a loan?", "cash value through a loan"),
            ("Which rider is included with business-owned policies only?", "Supplemental Exchange Rider"),
        ],
    }

    def test_each_library_pdf_answers_grounded_questions_and_refuses_out_of_scope(self) -> None:
        for file_name, cases in self.QUESTIONS.items():
            with self.subTest(file_name=file_name):
                _build_index([PDF_LIBRARY_DIR / file_name])
                for question, expected in cases:
                    answer, chunks = _ask(f"According to {file_name}, {question}")
                    self.assertNotEqual(answer, NOT_FOUND_MESSAGE, question)
                    self.assertIn(expected.lower(), answer.lower())
                    self.assertTrue(all(chunk["metadata"]["file_name"] == file_name for chunk in chunks))

                answer, _ = _ask(f"According to {file_name}, what auto insurance deductible is listed?")
                self.assertEqual(answer, NOT_FOUND_MESSAGE)

    def test_accumulation_whole_life_refuses_house_fire_insurance_question(self) -> None:
        file_name = "penn-mutual-accumulation-whole-life-client-brochure.pdf"
        _build_index([PDF_LIBRARY_DIR / file_name])

        answer, chunks = _ask("Does this document say I can insure my house against fire?")

        self.assertEqual(answer, NOT_FOUND_MESSAGE)
        self.assertTrue(all(chunk["metadata"]["file_name"] == file_name for chunk in chunks))

    def test_term_life_advantage_returns_both_term_products(self) -> None:
        file_name = "penn-mutual-term-life-advantage-bulletin.pdf"
        _build_index([PDF_LIBRARY_DIR / file_name])

        answer, chunks = _ask("What are the two term products in Term Life Advantage?")

        self.assertIn("Protection Non-Convertible Term", answer)
        self.assertIn("Guaranteed Convertible Term", answer)
        self.assertTrue(chunks)
        self.assertTrue(all(chunk["metadata"]["file_name"] == file_name for chunk in chunks))

    def test_multi_pdf_named_scope_prevents_cross_document_contamination(self) -> None:
        rider_pdf = PDF_LIBRARY_DIR / "penn-mutual-guaranteed-protection-ul-riders.pdf"
        versatile_pdf = PDF_LIBRARY_DIR / "penn-mutual-versatile-choice-whole-life-brochure.pdf"
        _build_index([rider_pdf, versatile_pdf])

        answer, chunks = _ask(
            "According to penn-mutual-versatile-choice-whole-life-brochure.pdf, "
            "which rider is included with business-owned policies only?"
        )

        self.assertIn("Supplemental Exchange Rider", answer)
        self.assertTrue(chunks)
        self.assertTrue(all(chunk["metadata"]["file_name"] == versatile_pdf.name for chunk in chunks))

    def test_uploaded_pdf_path_keeps_citation_and_answers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            upload_path = Path(temp_dir) / "uploaded-benefit-test.pdf"
            document = fitz.open()
            page = document.new_page()
            page.insert_text(
                (72, 72),
                "Uploaded Benefit Test. Amount: $12,345. Benefit Amount: $12,345.",
            )
            document.save(upload_path)
            document.close()

            _build_index([upload_path])
            answer, chunks = _ask("According to uploaded-benefit-test.pdf, what amount is listed?")

        self.assertIn("$12,345", answer)
        self.assertTrue(chunks)
        self.assertEqual(chunks[0]["metadata"]["file_name"], "uploaded-benefit-test.pdf")


if __name__ == "__main__":
    unittest.main()
