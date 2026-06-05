from __future__ import annotations

import unittest
from unittest.mock import patch

from src.answer_generator import NO_LLM_PROVIDER_MESSAGE, _get_fallback_pipeline, answer_question


class LlmProviderFallbackTests(unittest.TestCase):
    def test_ollama_unavailable_uses_local_fallback_llm_not_rule_based_answer(self) -> None:
        chunks = [
            {
                "text": "Jane Doe is the policy owner listed on this document. Owner: Jane Doe.",
                "metadata": {
                    "file_name": "owner-test.png",
                    "page_number": 1,
                    "normalized_ocr_text": "Owner: Jane Doe. Product: Accumulation Whole Life.",
                },
                "relevance_score": 1.0,
                "debug": {"lexical_score": 1.0},
            }
        ]

        fake_generator = lambda *args, **kwargs: [{"generated_text": "The owner is Jane Doe. (Source 1)"}]
        _get_fallback_pipeline.cache_clear()
        with patch("src.answer_generator.is_ollama_available", return_value=False), patch(
            "src.answer_generator.generate_with_ollama",
            side_effect=AssertionError("Ollama should not be used in this test."),
        ), patch(
            "src.answer_generator._get_fallback_pipeline",
            return_value=fake_generator,
        ) as fallback_model:
            answer, used_llm = answer_question("Who is the owner in owner-test.png?", chunks)

        self.assertTrue(used_llm)
        fallback_model.assert_called_once()
        self.assertIn("Jane Doe", answer)
        self.assertNotIn("Based only on the retrieved source text", answer)

    def test_clear_error_when_no_llm_provider_can_run(self) -> None:
        chunks = [
            {
                "text": "Policy Number: PM-12345",
                "metadata": {
                    "file_name": "policy-number-test.png",
                    "page_number": 1,
                    "normalized_ocr_text": "Policy Number: PM-12345",
                    "entity_types": "policy_number",
                },
                "relevance_score": 1.0,
                "debug": {"lexical_score": 1.0},
            }
        ]

        _get_fallback_pipeline.cache_clear()
        with patch("src.answer_generator.is_ollama_available", return_value=False), patch(
            "src.answer_generator._get_fallback_pipeline",
            side_effect=RuntimeError("missing model"),
        ):
            answer, used_llm = answer_question("What is the policy number in policy-number-test.png?", chunks)

        self.assertFalse(used_llm)
        self.assertEqual(answer, NO_LLM_PROVIDER_MESSAGE)


if __name__ == "__main__":
    unittest.main()
