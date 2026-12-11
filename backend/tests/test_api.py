"""Production API tests for FastAPI routes, GIS gates, STAC integration, and static serving."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from rasterio.transform import from_bounds

from backend.app.main import (
    OUTPUTS_DIR,
    PREVIEWS_DIR,
    WEIGHTS_PATH,
    _DYNAMIC_STAC_SCENES,
    _INDEXED_TILES,
    _SCENE_REGISTRY,
    _STAC_TILES,
    _is_place_query,
    app,
)
from backend.app.services.geo_ops import check_crs_match, compute_registration_error, mask_to_geojson


def _make_textured_pair(dir_a: Path, dir_b: Path, name: str, shift_x: int = 0) -> tuple[Path, Path]:
    """Create a realistic textured 256x256 RGB image pair with an added change block."""
    rng = np.random.default_rng(17)
    arr_a = rng.integers(35, 85, (256, 256, 3), dtype=np.uint8)
    arr_a[20:240, 120:136] = [130, 130, 125]
    arr_b = arr_a.copy()
    if shift_x != 0:
        arr_b = np.roll(arr_b, shift=shift_x, axis=1)
    else:
        arr_b[70:135, 65:130] = [225, 220, 210]

    path_a = dir_a / f"{name}_A.png"
    path_b = dir_b / f"{name}_B.png"
    dir_a.mkdir(parents=True, exist_ok=True)
    dir_b.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_a, mode="RGB").save(path_a)
    Image.fromarray(arr_b, mode="RGB").save(path_b)
    return path_a, path_b


class BackendApiProductionTests(unittest.TestCase):
    """Verify REST endpoints, locked schemas, GIS gates, CORS, and static PNG serving."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_docs_and_root_redirect(self) -> None:
        """GET /, /docs, and /api/v1/health should respond with expected status and CORS."""
        from backend.app.main import DATA_DIR as MAIN_DATA_DIR
        from backend.app.services import search_service

        self.assertEqual(search_service.DATA_DIR.resolve(), MAIN_DATA_DIR.resolve())

        resp = self.client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "http://localhost:5173")

        payload = resp.json()
        self.assertEqual(payload["status"], "ok")
        self.assertIn("siamese_unet", payload["models"])
        self.assertIn("remote_clip", payload["models"])
        self.assertGreaterEqual(payload["indexed_tiles_count"], 0)

        docs_resp = self.client.get("/docs")
        self.assertEqual(docs_resp.status_code, 200)

        root_resp = self.client.get("/", follow_redirects=False)
        self.assertIn(root_resp.status_code, (302, 307))
        self.assertEqual(root_resp.headers.get("location"), "/docs")

    def test_search_and_comparison_end_to_end(self) -> None:
        """POST /api/v1/search pairs feed /api/v1/comparisons and serve valid static PNGs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_data = Path(tmp)
            tiles_a = tmp_data / "tiles" / "A"
            tiles_b = tmp_data / "tiles" / "B"
            tiles_a.mkdir(parents=True)
            tiles_b.mkdir(parents=True)

            rng = np.random.default_rng(42)
            arr_a = rng.integers(30, 80, (256, 256, 3), dtype=np.uint8)
            arr_b = arr_a.copy()
            arr_b[64:144, 64:144] = [230, 225, 215]
            Image.fromarray(arr_a).save(tiles_a / "unit_port.png")
            Image.fromarray(arr_b).save(tiles_b / "unit_port.png")

            dates_manifest = {
                "unit_port": {
                    "tile_id": "unit_port",
                    "scene_a_id": "S2A_UNIT_A",
                    "scene_b_id": "S2B_UNIT_B",
                    "acquisition_date": "2024-11-05",
                    "acquisition_date_a": "2024-01-15",
                    "acquisition_date_b": "2024-11-05",
                    "cloud_cover": 3.2,
                    "bbox": [80.28, 13.08, 80.30, 13.10],
                }
            }
            (tmp_data / "tiles_dates.json").write_text(json.dumps(dates_manifest), encoding="utf-8")

            # Also test static serving from the app's configured OUTPUTS_DIR/PREVIEWS_DIR
            prev_a, prev_b = _make_textured_pair(PREVIEWS_DIR, PREVIEWS_DIR, "unit_static")
            try:
                with patch("backend.app.main.DATA_DIR", tmp_data), \
                     patch("backend.app.main._REAL_STAC_TILES", {}), \
                     patch("backend.app.main._STAC_TILES", {}), \
                     patch("backend.app.main._fetch_dynamic_scenes_for_request", return_value=[]), \
                     patch("backend.app.main.search_service.search_tiles", side_effect=NotImplementedError), \
                     patch("backend.app.main.search_service.semantic_search", side_effect=NotImplementedError):
                    search_resp = self.client.post(
                        "/api/v1/search",
                        json={
                            "query": "unit port",
                            "bbox": [80.25, 13.05, 80.35, 13.15],
                            "date_from": "2024-01-01",
                            "date_to": "2024-12-31",
                            "top_k": 4,
                        },
                    )
                self.assertEqual(search_resp.status_code, 200)
                sdata = search_resp.json()
                self.assertEqual(sdata["total"], 2)
                self.assertEqual(sdata["results"][0]["tile_id"], "S2A_UNIT_A")
                self.assertEqual(sdata["results"][1]["tile_id"], "S2B_UNIT_B")
                self.assertEqual(sdata["results"][0]["metadata"]["location_key"], "unit_port")

                # Verify comparison works on the returned Before/After pair
                if WEIGHTS_PATH.is_file():
                    cmp_resp = self.client.post(
                        "/api/v1/comparisons",
                        json={
                            "scene_a_id": "S2A_UNIT_A",
                            "scene_b_id": "S2B_UNIT_B",
                            "threshold": 0.45,
                        },
                    )
                else:
                    fake_mask = np.zeros((256, 256), dtype=np.uint8)
                    fake_mask[64:144, 64:144] = 1
                    fake_prob = np.full((256, 256), 0.88, dtype=np.float32)
                    with patch(
                        "backend.app.main.infer_cd.predict_change",
                        return_value={"binary_mask": fake_mask, "prob_map": fake_prob, "confidence": 0.88},
                    ), patch("backend.app.main.WEIGHTS_PATH", prev_a):
                        cmp_resp = self.client.post(
                            "/api/v1/comparisons",
                            json={"tile_id": "unit_static", "threshold": 0.5},
                        )

                self.assertEqual(cmp_resp.status_code, 200)
                cdata = cmp_resp.json()
                expected_keys = {
                    "comparison_id",
                    "registration_error_px",
                    "changed_area_sqm",
                    "confidence",
                    "before_image_url",
                    "after_image_url",
                    "mask_image_url",
                    "change_geojson",
                    "semantic_transitions",
                }
                self.assertEqual(set(cdata.keys()), expected_keys)
                self.assertGreater(cdata["changed_area_sqm"], 0.0)
                self.assertGreater(cdata["confidence"], 0.0)
                self.assertEqual(cdata["change_geojson"]["type"], "FeatureCollection")
                self.assertGreaterEqual(len(cdata["change_geojson"]["features"]), 1)

                # Verify static mask URL resolves cleanly with PNG header
                mask_resp = self.client.get(cdata["mask_image_url"], headers={"Origin": "http://localhost:5173"})
                self.assertEqual(mask_resp.status_code, 200)
                self.assertEqual(mask_resp.headers.get("content-type"), "image/png")
                self.assertTrue(mask_resp.content.startswith(b"\x89PNG\r\n\x1a\n"))
            finally:
                _INDEXED_TILES.pop("S2A_UNIT_A", None)
                _INDEXED_TILES.pop("S2B_UNIT_B", None)
                _INDEXED_TILES.pop("unit_port", None)
                prev_a.unlink(missing_ok=True)
                prev_b.unlink(missing_ok=True)
                (OUTPUTS_DIR / "cmp_unit_port_mask.png").unlink(missing_ok=True)
                (OUTPUTS_DIR / "cmp_unit_static_mask.png").unlink(missing_ok=True)

    def test_comparison_error_gates(self) -> None:
        """Missing tiles return 404, misaligned/CRS-mismatched pairs return 400, invalid 422."""
        missing_resp = self.client.post("/api/v1/comparisons", json={"tile_id": "does_not_exist"})
        self.assertEqual(missing_resp.status_code, 404)

        invalid_req = self.client.post("/api/v1/comparisons", json={"threshold": 0.5})
        self.assertEqual(invalid_req.status_code, 422)

        path_a, path_b = _make_textured_pair(PREVIEWS_DIR, PREVIEWS_DIR, "unit_shifted", shift_x=8)
        try:
            err = compute_registration_error(path_a, path_b)
            self.assertGreater(err, 5.0)

            misaligned_resp = self.client.post(
                "/api/v1/comparisons",
                json={"tile_id": "unit_shifted", "threshold": 0.5},
            )
            self.assertEqual(misaligned_resp.status_code, 400)
            self.assertIn("exceeds safe quality threshold", misaligned_resp.json()["detail"])

            with patch("backend.app.main.geo_ops.check_crs_match", return_value=False):
                crs_resp = self.client.post(
                    "/api/v1/comparisons",
                    json={"tile_id": "unit_shifted", "threshold": 0.5},
                )
            self.assertEqual(crs_resp.status_code, 400)
            self.assertIn("CRS mismatch", crs_resp.json()["detail"])
        finally:
            path_a.unlink(missing_ok=True)
            path_b.unlink(missing_ok=True)

    def test_stac_fetch_and_geo_ops_vectorization(self) -> None:
        """POST /api/v1/tiles/fetch + geo_ops.mask_to_geojson produces valid EPSG:4326 features."""
        tile_id = "unit_stac_fetch"
        path_a, path_b = _make_textured_pair(PREVIEWS_DIR, PREVIEWS_DIR, tile_id)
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
            "registration_error_px": 0.0,
            "before_image_url": f"/static/previews/{tile_id}_A.png",
            "after_image_url": f"/static/previews/{tile_id}_B.png",
            "source": "earth-search-stac",
        }
        try:
            with patch("backend.app.main.stac_fetcher.fetch_sentinel2_pair", return_value=mock_tile), \
                 patch("backend.app.main.stac_fetcher.save_stac_manifest"):
                fetch_resp = self.client.post(
                    "/api/v1/tiles/fetch",
                    json={"bbox": [77.58, 12.96, 77.60, 12.98], "tile_id": tile_id},
                )
            self.assertEqual(fetch_resp.status_code, 200)
            self.assertEqual(fetch_resp.json()["tile_id"], tile_id)

            self.assertTrue(check_crs_match(path_a, path_b))
            mask = np.zeros((256, 256), dtype=np.uint8)
            mask[70:135, 65:130] = 1
            prob = np.full((256, 256), 0.85, dtype=np.float32)
            fc = mask_to_geojson(
                mask,
                transform=from_bounds(77.58, 12.96, 77.60, 12.98, 256, 256),
                crs="EPSG:4326",
                prob_map=prob,
                tile_id=tile_id,
            )
            self.assertEqual(fc["type"], "FeatureCollection")
            self.assertEqual(len(fc["features"]), 1)
            self.assertGreater(fc["features"][0]["properties"]["area_sqm"], 10000.0)
            self.assertAlmostEqual(fc["features"][0]["properties"]["confidence"], 0.85, places=2)
        finally:
            _STAC_TILES.pop(tile_id, None)
            path_a.unlink(missing_ok=True)
            path_b.unlink(missing_ok=True)

    def test_global_place_query_and_arbitrary_date_pair_comparison(self) -> None:
        """Place queries geocode + return multi-date scenes; any two dates can be compared."""
        self.assertTrue(_is_place_query("Hyderabad"))
        self.assertTrue(_is_place_query("Dubai Marina"))
        self.assertFalse(_is_place_query("built-up areas"))
        self.assertFalse(_is_place_query("dense vegetation"))

        p1, p2 = _make_textured_pair(PREVIEWS_DIR, PREVIEWS_DIR, "unit_place_1")
        _, p3 = _make_textured_pair(PREVIEWS_DIR, PREVIEWS_DIR, "unit_place_2")
        fake_scenes = [
            {
                "scene_id": "hyd_2023_02",
                "stac_item_id": "S2A_HYD_1",
                "location_key": "hyderabad",
                "location_name": "Hyderabad (2023-02-10)",
                "acquisition_date": "2023-02-10",
                "cloud_cover": 2.0,
                "bbox": [78.46, 17.35, 78.48, 17.37],
                "image_url": "/static/previews/unit_place_1_A.png",
                "image_path": str(p1),
                "sensor": "Sentinel-2 L2A (STAC)",
                "source": "earth-search-stac",
            },
            {
                "scene_id": "hyd_2024_01",
                "stac_item_id": "S2A_HYD_2",
                "location_key": "hyderabad",
                "location_name": "Hyderabad (2024-01-15)",
                "acquisition_date": "2024-01-15",
                "cloud_cover": 4.0,
                "bbox": [78.46, 17.35, 78.48, 17.37],
                "image_url": "/static/previews/unit_place_1_B.png",
                "image_path": str(p2),
                "sensor": "Sentinel-2 L2A (STAC)",
                "source": "earth-search-stac",
            },
            {
                "scene_id": "hyd_2024_12",
                "stac_item_id": "S2B_HYD_3",
                "location_key": "hyderabad",
                "location_name": "Hyderabad (2024-12-10)",
                "acquisition_date": "2024-12-10",
                "cloud_cover": 1.5,
                "bbox": [78.46, 17.35, 78.48, 17.37],
                "image_url": "/static/previews/unit_place_2_B.png",
                "image_path": str(p3),
                "sensor": "Sentinel-2 L2A (STAC)",
                "source": "earth-search-stac",
            },
        ]
        try:
            with patch(
                "backend.app.main.stac_fetcher.geocode_place",
                return_value={"name": "Hyderabad", "slug": "hyderabad", "bbox": [78.46, 17.35, 78.48, 17.37]},
            ), patch(
                "backend.app.main.stac_fetcher.fetch_sentinel2_scenes",
                return_value=fake_scenes,
            ), patch("backend.app.main._save_dynamic_scenes"):
                s_resp = self.client.post(
                    "/api/v1/search",
                    json={"query": "Hyderabad", "date_from": "2023-01-01", "date_to": "2024-12-31", "top_k": 6},
                )
            self.assertEqual(s_resp.status_code, 200)
            items = s_resp.json()["results"]
            self.assertEqual(len(items), 3)
            self.assertEqual([i["tile_id"] for i in items], ["hyd_2023_02", "hyd_2024_01", "hyd_2024_12"])

            # Compare 1st date vs 3rd date (arbitrary pair selection)
            if WEIGHTS_PATH.is_file():
                cmp_resp = self.client.post(
                    "/api/v1/comparisons",
                    json={"scene_a_id": "hyd_2023_02", "scene_b_id": "hyd_2024_12", "threshold": 0.45},
                )
            else:
                fake_mask = np.zeros((256, 256), dtype=np.uint8)
                fake_mask[70:135, 65:130] = 1
                fake_prob = np.full((256, 256), 0.85, dtype=np.float32)
                with patch(
                    "backend.app.main.infer_cd.predict_change",
                    return_value={"binary_mask": fake_mask, "prob_map": fake_prob, "confidence": 0.85},
                ), patch("backend.app.main.WEIGHTS_PATH", p1):
                    cmp_resp = self.client.post(
                        "/api/v1/comparisons",
                        json={"scene_a_id": "hyd_2023_02", "scene_b_id": "hyd_2024_12", "threshold": 0.45},
                    )
            self.assertEqual(cmp_resp.status_code, 200)
            cdata = cmp_resp.json()
            self.assertGreater(cdata["changed_area_sqm"], 0.0)
            self.assertEqual(cdata["before_image_url"], "/static/previews/unit_place_1_A.png")
            self.assertEqual(cdata["after_image_url"], "/static/previews/unit_place_2_B.png")
        finally:
            for k in list(_DYNAMIC_STAC_SCENES.keys()):
                if k.startswith("hyderabad|"):
                    _DYNAMIC_STAC_SCENES.pop(k, None)
            for sid in ("hyd_2023_02", "hyd_2024_01", "hyd_2024_12"):
                _SCENE_REGISTRY.pop(sid, None)
            p1.unlink(missing_ok=True)
            p2.unlink(missing_ok=True)
            p3.unlink(missing_ok=True)
            (OUTPUTS_DIR / "cmp_hyd_2023_02__hyd_2024_12_mask.png").unlink(missing_ok=True)

    def test_natural_query_decoding_and_landcover_classification(self) -> None:
        """Natural-text queries extract location + inline years; mask regions classify veg vs infra."""
        from backend.app.main import _parse_natural_query

        parsed = _parse_natural_query("vegetation loss near hyderabad between 2023 and 2024")
        self.assertEqual(parsed["place_query"].lower(), "hyderabad")
        self.assertEqual(parsed["date_from"], "2023-01-01")
        self.assertEqual(parsed["date_to"], "2024-12-31")
        self.assertIn("vegetation", parsed["intent_tokens"])

        parsed_urban = _parse_natural_query("show me urban growth in bangalore")
        self.assertEqual(parsed_urban["place_query"].lower(), "bangalore")
        self.assertIn("urban", parsed_urban["intent_tokens"])

        parsed_coords = _parse_natural_query("17.385, 78.486")
        self.assertEqual(parsed_coords["coords"], (17.385, 78.486))
        self.assertEqual(parsed_coords["place_query"], "")

        parsed_clear = _parse_natural_query("cloud-free bangalore 2024")
        self.assertEqual(parsed_clear["place_query"].lower(), "bangalore")
        self.assertEqual(parsed_clear["max_cloud_cover"], 10.0)
        self.assertEqual(parsed_clear["date_from"], "2024-01-01")
        self.assertEqual(parsed_clear["date_to"], "2024-12-31")

        # Synthetic 256x256 RGB pairs:
        # Region 1 (rows 20..80, cols 20..80): green forest -> bright concrete (infrastructure)
        # Region 2 (rows 150..210, cols 150..210): green forest -> dark brown soil (vegetation_loss)
        img_a = np.full((256, 256, 3), 90, dtype=np.uint8)
        img_a[20:80, 20:80] = [40, 140, 45]
        img_a[150:210, 150:210] = [45, 145, 50]

        img_b = img_a.copy()
        img_b[20:80, 20:80] = [215, 215, 220]
        img_b[150:210, 150:210] = [110, 80, 55]

        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[20:80, 20:80] = 1
        mask[150:210, 150:210] = 1
        prob = np.full((256, 256), 0.9, dtype=np.float32)

        fc = mask_to_geojson(
            mask,
            transform=from_bounds(77.58, 12.96, 77.60, 12.98, 256, 256),
            crs="EPSG:4326",
            prob_map=prob,
            tile_id="landcover_unit",
            img_a=img_a,
            img_b=img_b,
        )
        categories = {f["properties"]["category"] for f in fc["features"]}
        self.assertIn("infrastructure", categories)
        self.assertIn("vegetation_loss", categories)

    def test_second_semantic_transitions_wiring_and_fallback(self) -> None:
        """ComparisonResponse exposes SECOND semantic_transitions when weights exist, else {}."""
        p1, p2 = _make_textured_pair(PREVIEWS_DIR, PREVIEWS_DIR, "unit_scd_pair")
        fake_mask = np.zeros((256, 256), dtype=np.uint8)
        fake_mask[40:100, 40:100] = 1
        fake_prob = np.full((256, 256), 0.88, dtype=np.float32)
        try:
            with patch(
                "backend.app.main.infer_cd.predict_change",
                return_value={"binary_mask": fake_mask, "prob_map": fake_prob, "confidence": 0.88},
            ), patch("backend.app.main.WEIGHTS_PATH", p1), patch(
                "backend.app.main.SECOND_WEIGHTS_PATH", p1
            ), patch(
                "backend.app.main.infer_cd.predict_change_detailed",
                return_value={
                    "binary_mask": fake_mask,
                    "prob_map": fake_prob,
                    "confidence": 0.88,
                    "transitions": {"non_veg_ground -> building": 1700, "low_vegetation -> building": 429},
                },
            ):
                resp = self.client.post(
                    "/api/v1/comparisons",
                    json={"tile_id": "unit_scd_pair", "threshold": 0.5},
                )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(
                resp.json()["semantic_transitions"],
                {"non_veg_ground -> building": 1700, "low_vegetation -> building": 429},
            )
        finally:
            p1.unlink(missing_ok=True)
            p2.unlink(missing_ok=True)
            (OUTPUTS_DIR / "cmp_unit_scd_pair_mask.png").unlink(missing_ok=True)

    def test_dynamic_span_km_scaling_and_validation(self) -> None:
        """Dynamic span_km (1..10 km) scales output pixel size at ~10 m/px and validates bounds."""
        from backend.app.main import _estimate_pixel_area_sqm
        from backend.app.services.stac_fetcher import compute_output_shape, span_km_to_bbox

        box_1 = span_km_to_bbox(17.385, 78.486, 1.0)
        box_25 = span_km_to_bbox(17.385, 78.486, 2.5)
        box_5 = span_km_to_bbox(17.385, 78.486, 5.0)
        box_10 = span_km_to_bbox(17.385, 78.486, 10.0)

        self.assertEqual(compute_output_shape(box_1), (128, 128))
        self.assertEqual(compute_output_shape(box_25), (256, 256))
        self.assertEqual(compute_output_shape(box_5), (512, 512))
        h10, w10 = compute_output_shape(box_10)
        self.assertEqual(h10, w10)
        self.assertIn(h10, (992, 1024))

        px_area_5 = _estimate_pixel_area_sqm(box_5, size=512, height=512)
        self.assertGreater(px_area_5, 80.0)
        self.assertLess(px_area_5, 115.0)

        bad_low = self.client.post("/api/v1/search", json={"query": "Hyderabad", "span_km": 0.5})
        self.assertEqual(bad_low.status_code, 422)
        bad_high = self.client.post("/api/v1/search", json={"query": "Hyderabad", "span_km": 15.0})
        self.assertEqual(bad_high.status_code, 422)


if __name__ == "__main__":
    unittest.main()
