# Handoff: Member 3 (Backend API & STAC Integration)

- **Branch:** `main` (`cfd15af`) / `feat/backend-api`
- **Status:** STAC pipeline live; 3 unit test assertions need mock alignment

## Member 1 Coordinator Requests (Please Update Below & Push)
1. **Swap in the new 10 m Sentinel-2 `weights/siamese_unet.pth`:**
   - Verified locally against `backend.app.main:app` on Whitefield STAC (`2019→2026`): HTTP `200`, `changed_area_sqm: 3789236.94`, `confidence: 0.849`, `85` GeoJSON features.
2. **Fix 3 failing tests in `backend/tests/test_api.py` (observed on `main` `cfd15af`):**
   - `test_comparisons_locked_schema_and_static_images`: patch `backend.app.main.geo_ops.compute_registration_error` (return `0.38`) alongside `WEIGHTS_PATH`.
   - `test_comparison_error_gates`: patch `geo_ops.compute_registration_error` to return `6.42` for `tile_misaligned` (its generated preview PNGs are identical on disk, so live phase-correlation returns `~0.0`).
   - `test_stac_tile_fetch_and_comparison_pipeline`: patch `geo_ops.compute_registration_error` (return `0.25`) for the synthetic bright-box test tile.
3. **Check `FAISS_INDEX_PATH` alignment with Member 2:**
   - `backend/app/main.py` checks `DATA_DIR / "remoteclip.faiss"`, while `ml/search_index.py` writes `tiles.faiss` + `tiles_meta.json`.

## Member 3 Updates
- *(Member 3 laptop: record completed fixes, `backend/tests` pass output, and blockers here.)*
