# Handoff: Member 3 (Backend API & STAC Integration)

- **Branch:** `main` (`67ffc27` + Member 3 `PROJECT_ROOT` fix)
- **Status:** `search_service.PROJECT_ROOT` fixed; `backend/tests` 5/5 passing; awaiting local OSCD `siamese_unet.pth` file drop

## Coordinator Requests (`67ffc27`) — Status
1. **Fix `PROJECT_ROOT` in `backend/app/services/search_service.py` (line 12):**
   - **Resolved:** Updated `PROJECT_ROOT` from `parents[2]` (`backend/`) to `parents[3]` (repo root `sat_TS/`) so `DATA_DIR` resolves to `data/` and `get_indexed_count()` reads `data/tiles.faiss`.
   - Added regression check in `backend/tests/test_api.py` (`test_health_docs_and_root_redirect`) asserting `search_service.DATA_DIR.resolve() == main.DATA_DIR.resolve()`.
2. **Swap in the new 10 m OSCD-adapted `weights/siamese_unet.pth` (`57,722,221` bytes):**
   - **Pending local file drop:** Local `weights/siamese_unet.pth` (`57,724,717` bytes) is still the earlier LEVIR-CD checkpoint (`epoch=20`, `val_f1=0.8888`) and no Drive file is present in `Downloads/` yet. Once downloaded into `weights/siamese_unet.pth`, direct `predict_change()` inference on 10 m STAC tiles activates automatically.

## Latest Verification
- `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v` → **5/5 PASSED** (`1.561s`).
