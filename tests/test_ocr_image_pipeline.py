from __future__ import annotations

import unittest
from pathlib import Path

from src.answer_generator import answer_question
from src.answerability import validate_answer
from src.config import NOT_FOUND_MESSAGE
from src.chunker import chunk_pages
from src.ocr import is_ocr_available, ocr_image
from src.pdf_loader import PageText
from src.retriever import _rerank
from src.utils import clean_text


IMAGE_ROOT = Path(__file__).resolve().parents[1] / "OCR images"
IMAGE_EXPECTATIONS = {
    "cricket.png": ["Cricket is a bat-and-ball game", "two teams of eleven players"],
    "Hockey.png": ["types of hockey", "field hockey", "floor hockey"],
    "MMA.png": ["martial arts"],
    "MS dhoni.png": ["Mahendra Singh Dhoni"],
    "News.png": ["Democratic Rally", "Sonny Rollins", "Felix Ros"],
    "Screenshot 2026-05-29 124609.png": ["Patrick Henry", "American attorney"],
    "Soccer.png": ["association football"],
    "Theopelus.png": ["Theophilus Parsons Chandler", "American architect"],
    "wit_half_dome_wiki.png": ["Half Dome", "8846 ft", "1,360 ft"],
}

REPORT_CASES = [
    ("What is hockey according to Hockey.png?", "Hockey.png", ["hockey"]),
    ("What is cricket according to cricket.png?", "cricket.png", ["bat-and-ball", "eleven players"]),
    ("According to Soccer.png, what is association football and how is it played?", "Soccer.png", ["team sport", "11 players"]),
    ("Who is MS Dhoni according to MS dhoni.png?", "MS dhoni.png", ["Indian professional cricketer", "wicket-keeper"]),
    ("According to News.png, what did the Democratic Rally win?", "News.png", ["most seats", "legislative election"]),
    ("According to News.png, who died at the age of 95?", "News.png", ["Sonny Rollins", "95"]),
    ("Who was Theophilus P. Chandler Jr. according to Theopelus.png?", "Theopelus.png", ["American architect", "late 19th"]),
    ("Where is Half Dome located according to wit_half_dome_wiki.png?", "wit_half_dome_wiki.png", ["Yosemite National Park", "California"]),
    ("According to wit_half_dome_wiki.png, what are Half Dome's elevation and prominence?", "wit_half_dome_wiki.png", ["8846 ft", "1,360 ft"]),
    ("According to Screenshot 2026-05-29 124609.png, what is Patrick Henry known for?", "Screenshot 2026-05-29 124609.png", ["Give me liberty", "Give me death"]),
    ("According to Hockey.png, which types of hockey are listed?", "Hockey.png", ["field hockey", "floor hockey"]),
    ("According to News.png, who won the Indianapolis 500?", "News.png", ["Felix Rosenqvist", "Indianapolis 500"]),
]


def _page_for_image(path: Path) -> PageText:
    from PIL import Image

    with Image.open(path) as image:
        result = ocr_image(image)
    return PageText(
        text=clean_text(result.text),
        file_name=path.name,
        file_path=str(path),
        page_number=1,
        file_hash=path.name,
        extraction_method="ocr",
        ocr_engine=result.engine,
        ocr_confidence=result.confidence,
        ocr_lines=result.lines,
        ocr_regions=tuple({key: value for key, value in region.items() if not key.startswith("_")} for region in result.regions),
    )


@unittest.skipUnless(IMAGE_ROOT.exists() and is_ocr_available(), "OCR image fixtures or OCR engine unavailable.")
class OcrImagePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pages = [_page_for_image(IMAGE_ROOT / relative) for relative in IMAGE_EXPECTATIONS]
        cls.chunks_by_file = {
            page.file_name: chunk_pages([page])
            for page in cls.pages
        }
        cls.all_chunks = []
        for chunks in cls.chunks_by_file.values():
            cls.all_chunks.extend(
                {
                    "id": chunk.id,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "distance": 0.7,
                }
                for chunk in chunks
            )

    def _ask(self, question: str, chunks: list[dict] | None = None) -> tuple[str, list[dict]]:
        candidate_chunks = chunks or self.all_chunks
        for file_name in IMAGE_EXPECTATIONS:
            if file_name.lower() in question.lower():
                candidate_chunks = [
                    chunk
                    for chunk in self.all_chunks
                    if chunk["metadata"].get("file_name") == file_name
                ]
                break
        reranked = _rerank(question, candidate_chunks)[:16]
        answer, _ = answer_question(question, reranked, use_ollama=False)
        return answer, reranked

    def test_all_available_images_produce_structured_region_chunks(self) -> None:
        self.assertEqual(len(self.pages), 9)
        for page in self.pages:
            with self.subTest(image=page.file_name):
                self.assertGreater(len(page.ocr_lines), 0)
                self.assertGreater(len(page.ocr_regions), 0)
                chunks = self.chunks_by_file[page.file_name]
                self.assertGreater(len(chunks), 0)
                self.assertTrue(all(chunk.metadata.get("region_type") for chunk in chunks))
                self.assertTrue(all("normalized_ocr_text" in chunk.metadata for chunk in chunks))

    def test_required_image_facts_are_isolated_in_chunks(self) -> None:
        for relative, expected_values in IMAGE_EXPECTATIONS.items():
            file_name = Path(relative).name
            chunk_text = "\n".join(chunk.text for chunk in self.chunks_by_file[file_name])
            with self.subTest(image=relative):
                for value in expected_values:
                    self.assertIn(value.lower(), chunk_text.lower())

    def test_reported_ocr_cases_answer_from_expected_image(self) -> None:
        for question, expected_file, expected_terms in REPORT_CASES:
            with self.subTest(question=question):
                answer, chunks = self._ask(question)
                self.assertNotEqual(answer, NOT_FOUND_MESSAGE)
                self.assertEqual(chunks[0]["metadata"]["file_name"], expected_file)
                self.assertIn(expected_file, answer)
                for term in expected_terms:
                    self.assertIn(term.lower(), answer.lower())

    def test_filename_scoped_refusal_stays_on_named_image(self) -> None:
        answer, chunks = self._ask("According to Hockey.png, what is the customer service phone number?")

        self.assertEqual(answer, NOT_FOUND_MESSAGE)
        self.assertTrue(chunks)
        self.assertTrue(all(chunk["metadata"]["file_name"] == "Hockey.png" for chunk in chunks[:5]))

    def test_numeric_claims_must_appear_in_ocr_evidence(self) -> None:
        answer, _ = self._ask("According to wit_half_dome_wiki.png, what are Half Dome's elevation and prominence?")
        result = validate_answer(
            "According to wit_half_dome_wiki.png, what are Half Dome's elevation and prominence?",
            answer,
            source_texts=[chunk.text for chunk in self.chunks_by_file["wit_half_dome_wiki.png"]],
        )

        self.assertTrue(result.answerable, result.reason)
        self.assertNotIn("4446 feet", answer)

    def test_multi_image_similar_terms_select_correct_source(self) -> None:
        answer, chunks = self._ask("What is cricket according to cricket.png?")

        self.assertEqual(chunks[0]["metadata"]["file_name"], "cricket.png")
        self.assertIn("cricket.png", answer)
        self.assertIn("eleven players", answer.lower())

    def test_cricket_player_count_question_uses_visible_count_evidence(self) -> None:
        answer, chunks = self._ask(
            "How many players play cricket?",
            chunks=[
                {
                    "id": chunk.id,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "distance": 0.7,
                }
                for chunk in self.chunks_by_file["cricket.png"]
            ],
        )

        self.assertEqual(chunks[0]["metadata"]["file_name"], "cricket.png")
        self.assertIn("eleven players", answer.lower())
        self.assertIn("cricket.png", answer)

    def test_cricket_team_count_question_uses_visible_count_evidence(self) -> None:
        cricket_chunks = [
            {
                "id": chunk.id,
                "text": chunk.text,
                "metadata": chunk.metadata,
                "distance": 0.7,
            }
            for chunk in self.chunks_by_file["cricket.png"]
        ]
        answer, chunks = self._ask("How many teams play cricket?", chunks=cricket_chunks)

        self.assertEqual(chunks[0]["metadata"]["file_name"], "cricket.png")
        self.assertIn("two teams", answer.lower())
        self.assertIn("cricket.png", answer)

    def test_adjacent_ocr_windows_recover_split_lines(self) -> None:
        answer, _ = self._ask("According to News.png, what did the Democratic Rally win?")

        self.assertIn("Cypriot legislative election", answer)

    def test_each_image_has_a_scoped_grounded_and_refusal_question(self) -> None:
        grounded_questions = {
            "cricket.png": ("What is cricket according to cricket.png?", "Cricket"),
            "Hockey.png": ("According to Hockey.png, which types of hockey are listed?", "field hockey"),
            "MMA.png": ("What is mixed martial arts according to MMA.png?", "full-contact"),
            "MS dhoni.png": ("Who is MS Dhoni according to MS dhoni.png?", "professional cricketer"),
            "News.png": ("According to News.png, who won the Indianapolis 500?", "Felix Rosenqvist"),
            "Screenshot 2026-05-29 124609.png": ("According to Screenshot 2026-05-29 124609.png, what is Patrick Henry known for?", "Give me liberty"),
            "Soccer.png": ("According to Soccer.png, what is association football and how is it played?", "11 players"),
            "Theopelus.png": ("Who was Theophilus P. Chandler Jr. according to Theopelus.png?", "American architect"),
            "wit_half_dome_wiki.png": ("Where is Half Dome located according to wit_half_dome_wiki.png?", "Yosemite"),
        }

        for file_name, (question, expected) in grounded_questions.items():
            with self.subTest(image=file_name, kind="grounded"):
                answer, chunks = self._ask(question)
                self.assertEqual(chunks[0]["metadata"]["file_name"], file_name)
                self.assertIn(expected.lower(), answer.lower())
            with self.subTest(image=file_name, kind="refusal"):
                answer, _ = self._ask(f"According to {file_name}, what is the customer service phone number?")
                self.assertEqual(answer, NOT_FOUND_MESSAGE)


if __name__ == "__main__":
    unittest.main()
