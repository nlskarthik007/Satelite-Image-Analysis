# Handoff: Member 3 (Backend API & STAC Integration)

- **Branch:** `main` (`a4159fd` + Member 3 update)
- **Status:** `backend/tests` 5/5 passing; `FAISS_INDEX_PATH` aligned; live STAC pipeline verified

## Member 1 Coordinator Requests — Status
1. **Swap in the new 10 m Sentinel-2 `weights/siamese_unet.pth`:**
   - **Pending file drop on this laptop:** Local `weights/siamese_unet.pth` (`57,724,717` bytes) is still the LEVIR-CD checkpoint (`epoch=20`, `val_f1=0.8888`); awaiting the Google Drive copy of the 10 m OSCD-adapted `weights/siamese_unet.pth` (`F1=0.4164`) to place at `weights/siamese_unet.pth`.
   - In the meantime, `backend/app/main.py` automatically runs `_siamese_encoder_ssim_change()` (using `SiameseUNet` encoder features + histogram-matched SSIM) when 10 m Sentinel-2 tiles return `0` pixels from the LEVIR-CD head, and will use direct `predict_change()` masks as soon as the OSCD checkpoint is placed.
2. **Backend unit tests (`backend/tests/test_api.py`):**
   - **Resolved & passing:** Rewrote `backend/tests/test_api.py` for production GIS/STAC contracts (zero mock catalog dependencies), using realistic textured test pairs and testing `geo_ops.compute_registration_error`, `check_crs_match`, `mask_to_geojson`, and `/api/v1/tiles/fetch`.
3. **Check `FAISS_INDEX_PATH` alignment with Member 2:**
   - **Resolved:** `FAISS_INDEX_PATH = DATA_DIR / "tiles.faiss"` is aligned in `backend/app/main.py`, matching `ml/search_index.py` (`tiles.faiss` + `tiles_meta.json`). `backend/app/services/search_service.py` queries `ml.search_index` when `data/tiles.faiss` is present, and `main.py` falls back to global Nominatim geocoding + multi-date Earth Search STAC scenes when `tiles.faiss` / `RemoteCLIP-ViT-B-32.pt` are absent locally.

## Member 3 Updates (`2026-12-12`)
- **Automated Tests:** `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v` → **5/5 PASSED** (`3.286s`).
- **Live STAC Probe (`POST /api/v1/tiles/fetch` → `POST /api/v1/comparisons`):**
  - Target: `whitefield_stac_probe` (`[77.74, 12.96, 77.764, 12.984]`, `2024-02-17` → `2026-03-28`)
  - Result: HTTP `200`, `registration_error_px = 0.1312`, `changed_area_sqm = 2567759.61`, `confidence = 0.7386`, `65` GeoJSON features, `/static/outputs/cmp_whitefield_stac_probe_mask.png`.
- **Additional Features Live on `main`:** Global Nominatim place search, multi-date STAC selection, and click-anywhere **Pick Tile** on the Leaflet map (`52cf2ff`).
