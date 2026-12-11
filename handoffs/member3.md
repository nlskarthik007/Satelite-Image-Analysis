# Handoff: Member 3 (Backend API & STAC Integration)

- **Branch:** `main` (`698f20e` + OSCD weights verification)
- **Status:** Complete — 10 m OSCD `weights/siamese_unet.pth` active; `backend/tests` 5/5 passing; live `/health` & `/comparisons` verified

## Coordinator Requests (`67ffc27`) — Status
1. **Fix `PROJECT_ROOT` in `backend/app/services/search_service.py` (line 12):**
   - **Resolved (`698f20e`):** Updated `PROJECT_ROOT` from `parents[2]` (`backend/`) to `parents[3]` (repo root `sat_TS/`) so `DATA_DIR` resolves to `data/` and `get_indexed_count()` reads `data/tiles.faiss`.
   - Regression check in `backend/tests/test_api.py` confirms `search_service.DATA_DIR.resolve() == main.DATA_DIR.resolve()`.
2. **Swap in the 10 m OSCD-adapted `weights/siamese_unet.pth` (`57,722,221` bytes):**
   - **Resolved:** Replaced `weights/siamese_unet.pth` (`57,722,221` bytes, `epoch=5`, OSCD checkpoint) in `weights/`.

## Latest Verification
- `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v` → **5/5 PASSED** (`2.525s`).
- `GET /api/v1/health` → `{"status": "ok", "models": {"siamese_unet": true, "remote_clip": false}, "indexed_tiles_count": 25}` (`remote_clip` will flip to `true` once `data/tiles.faiss` + `weights/RemoteCLIP-ViT-B-32.pt` are placed locally).
- `POST /api/v1/comparisons` (`blr_urban_expansion`, `threshold=0.5`) → HTTP `200`, `registration_error_px = 0.1569`, `changed_area_sqm = 682628.36`, `confidence = 0.8327`, `68` GeoJSON polygons, `/static/outputs/cmp_blr_urban_expansion_mask.png`.
