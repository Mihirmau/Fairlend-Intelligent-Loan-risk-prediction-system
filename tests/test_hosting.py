import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import allowed_origins, app


class HostingTests(unittest.TestCase):
    @patch.dict(os.environ, RENDER="true")
    def test_render_origin_validation(self):
        os.environ["FRONTEND_ORIGINS"] = "https://example.org/, https://app.example.org"
        self.assertEqual(allowed_origins(), ["https://example.org", "https://app.example.org"])
        for bad in ("", "*", "http://example.org", "https://example.org/path"):
            os.environ["FRONTEND_ORIGINS"] = bad
            with self.assertRaises(RuntimeError):
                allowed_origins()

    def test_health_and_preflight(self):
        client = TestClient(app)
        self.assertEqual(client.get("/healthz").json(), {"status": "ready"})
        headers = {"Origin": allowed_origins()[0],
                   "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "Content-Type, X-Workspace"}
        accepted = client.options("/v2/predict", headers=headers)
        self.assertEqual(accepted.headers["access-control-allow-origin"], headers["Origin"])
        headers["Origin"] = "https://not-allowed.invalid"
        denied = client.options("/v2/predict", headers=headers)
        self.assertEqual(denied.status_code, 400)
        self.assertNotIn("access-control-allow-origin", denied.headers)
