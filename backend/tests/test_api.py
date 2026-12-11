"""Smoke tests for Member 3 FastAPI routes, locked schemas, CORS, and static serving."""

import unittest

from fastapi.testclient import TestClient

from backend.app.main import app


class BackendApiSmokeTests(unittest.TestCase):
    """Verify REST API contracts, error gates, static assets, and CORS."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_endpoint_and_docs(self) -> None:
        """GET /api/v1/health and /docs should return HTTP 200 with model/index metadata."""
        resp = self.client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "http://localhost:5173")

        payload = resp.json()
        self.assertEqual(payload["status"], "ok")
        self.assertIn("siamese_unet", payload["models"])
        self.assertIn("remote_clip", payload["models"])
        self.assertGreaterEqual(payload["indexed_tiles_count"], 1)

        docs_resp = self.client.get("/docs")
        self.assertEqual(docs_resp.status_code, 200)

    def test_search_endpoint_deterministic_and_filtered(self) -> None:
        """POST /api/v1/search should return deterministic ranked tiles and respect filters."""
        resp = self.client.post(
            "/api/v1/search",
            json={"query": "built-up areas", "top_k": 3},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["query"], "built-up areas")
        self.assertEqual(data["total"], len(data["results"]))
        self.assertLessEqual(data["total"], 3)
        self.assertEqual(data["results"][0]["tile_id"], "tile_01")

        # Filter by Chennai port bbox (tile_04) and date range
        filtered_resp = self.client.post(
            "/api/v1/search",
            json={
                "query": "port infrastructure",
                "bbox": [80.25, 13.05, 80.35, 13.15],
                "date_from": "2024-09-01",
                "date_to": "2024-09-30",
                "top_k": 5,
            },
        )
        self.assertEqual(filtered_resp.status_code, 200)
        filtered = filtered_resp.json()
        self.assertEqual(filtered["total"], 1)
        self.assertEqual(filtered["results"][0]["tile_id"], "tile_04")

    def test_comparisons_locked_schema_and_static_images(self) -> None:
        """POST /api/v1/comparisons should return the locked schema and valid /static PNGs."""
        resp = self.client.post(
            "/api/v1/comparisons",
            json={"tile_id": "tile_01", "threshold": 0.5},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()

        expected_keys = {
            "comparison_id",
            "registration_error_px",
            "changed_area_sqm",
            "confidence",
            "before_image_url",
            "after_image_url",
            "mask_image_url",
            "change_geojson",
        }
        self.assertEqual(set(payload.keys()), expected_keys)
        self.assertEqual(payload["comparison_id"], "cmp_001")
        self.assertEqual(payload["registration_error_px"], 0.38)
        self.assertEqual(payload["changed_area_sqm"], 1420.5)
        self.assertEqual(payload["confidence"], 0.87)
        self.assertEqual(payload["change_geojson"]["type"], "FeatureCollection")
        self.assertGreaterEqual(len(payload["change_geojson"]["features"]), 1)

        # Verify scene_a_id + scene_b_id resolution produces the same comparison
        pair_resp = self.client.post(
            "/api/v1/comparisons",
            json={"scene_a_id": "scene_01_A", "scene_b_id": "scene_01_B"},
        )
        self.assertEqual(pair_resp.status_code, 200)
        self.assertEqual(pair_resp.json()["comparison_id"], "cmp_001")

        # Verify all static image URLs resolve with 200 and PNG magic bytes
        for url_key in ("before_image_url", "after_image_url", "mask_image_url"):
            img_resp = self.client.get(payload[url_key], headers={"Origin": "http://localhost:5173"})
            self.assertEqual(img_resp.status_code, 200, f"Failed static fetch for {url_key}")
            self.assertEqual(img_resp.headers.get("content-type"), "image/png")
            self.assertTrue(img_resp.content.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_comparison_error_gates(self) -> None:
        """Missing tile IDs return 404 and excessive registration error returns 400."""
        missing_resp = self.client.post(
            "/api/v1/comparisons",
            json={"tile_id": "does_not_exist"},
        )
        self.assertEqual(missing_resp.status_code, 404)
        self.assertIn("detail", missing_resp.json())

        misaligned_resp = self.client.post(
            "/api/v1/comparisons",
            json={"tile_id": "tile_misaligned"},
        )
        self.assertEqual(misaligned_resp.status_code, 400)
        self.assertIn("exceeds safe quality threshold", misaligned_resp.json()["detail"])

        invalid_req = self.client.post("/api/v1/comparisons", json={"threshold": 0.5})
        self.assertEqual(invalid_req.status_code, 422)


if __name__ == "__main__":
    unittest.main()
