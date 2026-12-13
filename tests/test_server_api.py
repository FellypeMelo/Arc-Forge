"""
Headless FastAPI server smoke tests (standalone worker import & REST API contract).
"""

import os
import sys
import tempfile
import unittest

try:
    from fastapi.testclient import TestClient
    HAS_FASTAPI = True
except Exception:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx TestClient not available in this python")
class TestHeadlessServerAPI(unittest.TestCase):
    def test_app_imports_standalone_and_serves_core_routes(self):
        from backend.server.app import create_app
        from backend.server.runner import XPURunner

        self.assertNotIn("gradio", sys.modules, "Headless worker must remain standalone without UI toolkits")

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            outputs_dir = os.path.join(tmp, "outputs")
            runner = XPURunner(models_dir=models_dir, outputs_dir=outputs_dir)
            app = create_app(runner=runner)
            client = TestClient(app)

            r_health = client.get("/api/v1/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "ok")

            r_models = client.get("/api/v1/models")
            self.assertEqual(r_models.status_code, 200)
            self.assertEqual(r_models.json()["models"], [])

            r_loras = client.get("/api/v1/loras")
            self.assertEqual(r_loras.status_code, 200)

            r_plan = client.post(
                "/api/v1/plan",
                json={"arch": "moss_image", "model_size_mb": 9500, "width": 2048, "height": 2048, "profile": "auto"},
            )
            self.assertEqual(r_plan.status_code, 200)
            plan = r_plan.json()
            self.assertTrue(plan["stage_isolation"])
            self.assertTrue(plan["tiled_diffusion"])
            self.assertEqual(plan["tiled_vae"], "single_pass")

            r_unload = client.post("/api/v1/models/unload")
            self.assertEqual(r_unload.status_code, 200)
            self.assertEqual(r_unload.json(), {"status": "unloaded", "previous_model": None})

            r_downloads = client.get("/api/v1/models/downloads")
            self.assertEqual(r_downloads.status_code, 200)
            self.assertEqual(r_downloads.json(), {"downloads": []})


if __name__ == "__main__":
    unittest.main()
