"""Integration checks against the shipped artifacts and a temporary history DB."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services import storage_service


class WorkspaceTest(unittest.TestCase):
    def test_scoring_governance_history_and_assistant(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            storage_service, "DB", Path(directory) / "test.db"
        ), TestClient(app) as client:
            client.headers["X-Workspace"] = "a" * 36
            features = client.get("/v2/schema").json()["features"]
            applicant = {
                key: spec["training_min"] if spec["type"] == "numeric"
                else spec["training_categories"][0]
                for key, spec in features.items()
            }
            body = {"applicant": applicant}
            self.assertEqual(client.post("/v2/predict", json={}).status_code, 422)
            result = client.post("/v2/predict", json=body).json()
            self.assertEqual(set(result["models"]), {"xgboost", "ebm"})
            trial = client.post("/v2/what-if", json=body).json()
            for name, score in result["models"].items():
                self.assertEqual(score["default_probability"], trial["models"][name]["default_probability"])
                self.assertFalse(score["production_approved"])
            self.assertEqual(len(client.get("/v2/predictions").json()["predictions"]), 1)
            blocked = dict(body, model_id="ebm_reweight_joint")
            self.assertEqual(client.post("/v2/predict", json=blocked).status_code, 503)
            pid = result["prediction_id"]
            question = {"message": "Compare models private-string", "prediction_id": pid}
            with patch.dict("os.environ", GEMINI_API_KEY="test", GEMINI_MODEL="test"), patch(
                "fairlend_assistant_demo.generate_text", side_effect=TimeoutError
            ) as provider:
                answer = client.post("/v2/assistant/chat", json=question).json()
                self.assertIn("Local report", answer["mode"])
                self.assertIn("EBM", answer["reply"])
                prompt = provider.call_args.args[0]
                self.assertNotIn(pid, prompt)
                self.assertNotIn("private-string", prompt)
                self.assertNotIn(str(applicant["Income"]), prompt)
            client.headers["X-Workspace"] = "b" * 36
            self.assertEqual(client.get("/v2/predictions").json()["predictions"], [])
            self.assertEqual(client.get("/v2/predictions/" + pid).status_code, 404)
            self.assertEqual(client.post("/v2/assistant/chat", json=question).status_code, 404)
