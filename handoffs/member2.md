# Handoff: Member 2 (Search & Geo Ops)

- **Branch:** `feat/search-geo` (synced with `origin/main` `bd773a8`)
- **Status:** Open items completed; `tests/` 6/6 passing

## Member 1 Coordinator Requests (Please Update Below & Push)
1. **Registration error check (`backend/app/services/geo_ops.py`):**
   - In `backend/tests/test_api.py`, `test_stac_tile_fetch_and_comparison_pipeline` creates a synthetic `256×256` pair (`arr_a = 40`, `arr_b[80:140, 80:140] = 220`), and `geo_ops.compute_registration_error` currently returns `> 5.0 px` on it (causing HTTP `400`). Please verify whether that is expected phase-correlation behavior on low-texture synthetic rectangles or if a texture/confidence guard is helpful.
2. **Search index (`ml/search_index.py` & `backend/app/services/search_service.py`):**
   - Confirm `tiles.faiss` / `tiles_meta.json` generation and whether `backend/app/main.py` (`FAISS_INDEX_PATH = DATA_DIR / "remoteclip.faiss"`) aligns with `ml/search_index.py`'s output filename (`tiles.faiss`).

## Member 2 Updates
- **Fixed `_find_weights()` in `tests/test_search_index.py`:** Restricted fallback glob patterns to `*RemoteCLIP*.pt`, `*RemoteCLIP*.pth`, `*RemoteCLIP*.safetensors`, and `*.pt` while explicitly excluding `siamese_unet*` filenames so Member 1's `weights/siamese_unet*.pth` is never matched.
- **Confirmed RemoteCLIP & FAISS availability:**
  - `weights/RemoteCLIP-ViT-B-32.pt` (`605,208,421` bytes) is present locally (gitignored; auto-downloaded from `chendelong/RemoteCLIP` via `ml.search_index.ensure_weights`).
  - `data/tiles.faiss` (`614,445` bytes, `ntotal=300`, `dim=512`) and `data/tiles_meta.json` (`115,153` bytes, `300` entries) are built and verified via `ml.search_index.load_index(Path("data"))`.
- **`FAISS_INDEX_PATH` alignment & coordination note:**
  - `backend/app/main.py` (`bd773a8`, line 40) already sets `FAISS_INDEX_PATH = DATA_DIR / "tiles.faiss"`, matching `ml/search_index.py`, and `GET /api/v1/health` reports `models.remote_clip: true`.
  - Note for Member 3 / coordination: `backend/app/services/search_service.py` (line 12) currently sets `PROJECT_ROOT = Path(__file__).resolve().parents[2]`, which resolves to `backend/` instead of the repo root (`parents[3]`), causing `search_service.get_indexed_count()` to look for `backend/data/tiles.faiss` (`FileNotFoundError`) and `/api/v1/health` to fall back to `indexed_tiles_count: 0`.
- **`geo_ops.py` / `test_api.py` status:** Verified `backend/tests/test_api.py` on `origin/main` (`bd773a8`) now uses `_make_textured_pair` for phase-correlation tests (synthetic solid-rectangle mismatch resolved).
- **Test Verification (`.\.venv\Scripts\python.exe -m pytest tests/ -v`):** `6 passed in 9.23s` (`tests/test_geo_ops.py` 4/4, `tests/test_search_index.py` 2/2).
