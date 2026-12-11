"""Smoke tests for Member 3 FastAPI routes, locked schemas, CORS, and static serving."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from backend.app.main import PREVIEWS_DIR, _INDEXED_TILES, _STAC_TILES, app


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
        with patch("backend.app.main.WEIGHTS_PATH", Path("weights/nonexistent_test.pth")):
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

    def test_stac_tile_fetch_and_comparison_pipeline(self) -> None:
        """POST /api/v1/tiles/fetch registers a STAC pair that runs through /api/v1/comparisons."""
        tile_id = "stac_test_unit"
        a_path = PREVIEWS_DIR / f"{tile_id}_A.png"
        b_path = PREVIEWS_DIR / f"{tile_id}_B.png"
        PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        arr_a = np.full((256, 256, 3), 40, dtype=np.uint8)
        arr_b = arr_a.copy()
        arr_b[80:140, 80:140] = 220
        Image.fromarray(arr_a).save(a_path)
        Image.fromarray(arr_b).save(b_path)

        mock_tile = {
            "tile_id": tile_id,
            "comparison_id": f"cmp_{tile_id}",
            "scene_a_id": "S2A_TEST_A",
            "scene_b_id": "S2B_TEST_B",
            "acquisition_date": "2024-12-08",
            "acquisition_date_a": "2024-02-10",
            "acquisition_date_b": "2024-12-08",
            "cloud_cover": 5.2,
            "bbox": [77.58, 12.96, 77.60, 12.98],
            "registration_error_px": 0.25,
            "before_image_url": f"/static/previews/{tile_id}_A.png",
            "after_image_url": f"/static/previews/{tile_id}_B.png",
            "source": "earth-search-stac",
        }

        try:
            with patch("backend.app.main.stac_fetcher.fetch_sentinel2_pair", return_value=mock_tile), \
                 patch("backend.app.main.stac_fetcher.save_stac_manifest"), \
                 patch("backend.app.main.WEIGHTS_PATH", Path("weights/nonexistent_test.pth")):
                fetch_resp = self.client.post(
                    "/api/v1/tiles/fetch",
                    json={"bbox": [77.58, 12.96, 77.60, 12.98], "tile_id": tile_id},
                )
                self.assertEqual(fetch_resp.status_code, 200)
                self.assertEqual(fetch_resp.json()["tile_id"], tile_id)

                cmp_resp = self.client.post(
                    "/api/v1/comparisons",
                    json={"tile_id": tile_id, "threshold": 0.5},
                )
                self.assertEqual(cmp_resp.status_code, 200)
                cmp_data = cmp_resp.json()
                self.assertGreater(cmp_data["changed_area_sqm"], 0.0)
                self.assertGreater(cmp_data["confidence"], 0.0)
                self.assertGreaterEqual(len(cmp_data["change_geojson"]["features"]), 1)
        finally:
            _STAC_TILES.pop(tile_id, None)
            a_path.unlink(missing_ok=True)
            b_path.unlink(missing_ok=True)

    def test_member2_search_tiles_and_geo_ops_integration(self) -> None:
        """Verify Member 2 search_tiles kwargs/dict contract and check_crs_match gate."""
        tile_id = "faiss_tile_99"
        a_path = PREVIEWS_DIR / f"{tile_id}_A.png"
        b_path = PREVIEWS_DIR / f"{tile_id}_B.png"
        PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        arr = np.full((256, 256, 3), 80, dtype=np.uint8)
        Image.fromarray(arr).save(a_path)
        Image.fromarray(arr).save(b_path)

        def fake_search_tiles(
            query: str,
            bbox: list[float] | None = None,
            date_from: str | None = None,
            date_to: str | None = None,
            top_k: int = 5,
        ) -> list[dict]:
            return [
                {
                    "tile_id": tile_id,
                    "score": 0.94,
                    "acquisition_date": "2024-08-15",
                    "cloud_cover": 1.5,
                    "bbox": bbox or [77.58, 12.96, 77.60, 12.98],
                    "preview_url": f"/static/previews/{tile_id}_A.png",
                    "before_image_url": f"/static/previews/{tile_id}_A.png",
                    "after_image_url": f"/static/previews/{tile_id}_B.png",
                    "metadata": {"source": "faiss-index"},
                }
            ]

        try:
            with patch("backend.app.main.search_service.search_tiles", fake_search_tiles, create=True):
                search_resp = self.client.post(
                    "/api/v1/search",
                    json={"query": "urban buildings", "top_k": 3},
                )
            self.assertEqual(search_resp.status_code, 200)
            res_item = search_resp.json()["results"][0]
            self.assertEqual(res_item["tile_id"], tile_id)
            self.assertEqual(res_item["metadata"]["location_key"], tile_id)

            # Verify CRS mismatch gate returns 400
            with patch("backend.app.main.geo_ops.check_crs_match", return_value=False):
                crs_resp = self.client.post(
                    "/api/v1/comparisons",
                    json={"tile_id": tile_id, "threshold": 0.5},
                )
            self.assertEqual(crs_resp.status_code, 400)
            self.assertIn("CRS mismatch", crs_resp.json()["detail"])
        finally:
            _INDEXED_TILES.pop(tile_id, None)
            a_path.unlink(missing_ok=True)
            b_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
