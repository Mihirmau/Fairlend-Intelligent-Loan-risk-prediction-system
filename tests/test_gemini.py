import os
import unittest
from unittest.mock import patch
from app.services import gemini


class GeminiBoundaryTests(unittest.TestCase):
    def test_no_personal_numbers(self):
        for message in ("Email jane@example.com", "Income 45000", "My name is Jane"):
            self.assertIsNone(gemini.clean_message(message))

    @patch.dict(os.environ, GEMINI_API_KEY="test_only")
    def test_metric_substitution(self):
        self.assertEqual(gemini.render("Risk **{{f0}}**", {"f0": "14%"}), "Risk **14%**")
        for answer in ("Risk 99%", "Risk {{f7}}", "test_only", "Approve the loan"):
            with self.assertRaises(gemini.Unverified):
                gemini.render(answer, {})

    def test_failure_reasons(self):
        for code, expected in [(429, "quota"), (404, "model"), (403, "access"), (504, "timed out")]:
            exc = Exception("private error")
            exc.code = code
            self.assertIn(expected, gemini.failure(exc))
            self.assertNotIn("private", gemini.failure(exc))
