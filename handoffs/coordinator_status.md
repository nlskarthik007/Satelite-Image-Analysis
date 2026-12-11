# Team Coordination Board (Maintained by Member 1)

**Last Updated:** 2026-12-12  
**Baseline `origin/main`:** `69c33c9` (Member 2 `feat/search-geo` & Member 3 `handoffs/member3.md` merged)  
**Open PRs:** None (`0` open)  
**GitHub Coordination Issue:** `#5` (`TS_sat Integration Coordination Board`, open, `5` comments)

---

## Current Project Status

| Workstream | Owner | Status | Latest Verified Result |
| :--- | :--- | :--- | :--- |
| **10 m Change Detection** | Member 1 (`feat/oscd-sentinel2`) | **Merged & Verified** | 10 m OSCD-adapted `weights/siamese_unet.pth` (`57,722,221` bytes); `ml/tests`: **10/10 OK** (`36.230s`). |
| **Search & Geo Ops** | Member 2 (`feat/search-geo`) | **Merged & Verified** | Fixed `_find_weights()` in `tests/test_search_index.py`; built `data/tiles.faiss` (`300` entries) + `RemoteCLIP-ViT-B-32.pt`. `tests/`: **6/6 passed** on Member 2's laptop (**4 passed, 2 skipped** locally without `RemoteCLIP-ViT-B-32.pt`). |
| **Backend API & STAC** | Member 3 (`feat/backend-api` / `main`) | **Merged; 1 path fix + weights drop left** | `backend/tests`: **5/5 OK** (`1.719s`); `FAISS_INDEX_PATH` aligned to `tiles.faiss`; live STAC probe + `Pick Tile` mode working. |

---

## Remaining Integration Items

### For Member 3 (`backend/app/services/search_service.py` & Weights)
1. **Fix `PROJECT_ROOT` in `backend/app/services/search_service.py` (line 12):**
   - Change `Path(__file__).resolve().parents[2]` (`backend/`) to `Path(__file__).resolve().parents[3]` (repo root) so `search_service.get_indexed_count()` reads `data/tiles.faiss` instead of `backend/data/tiles.faiss` and `/api/v1/health` reports the real `indexed_tiles_count`.
2. **Swap `weights/siamese_unet.pth`:**
   - Replace the old LEVIR-CD checkpoint (`57,724,717` bytes) with the 10 m OSCD-adapted `weights/siamese_unet.pth` (`57,722,221` bytes) from Google Drive.

### For Member 2 (`data/tiles.faiss` & `data/tiles_meta.json`)
1. Share `data/tiles.faiss` and `data/tiles_meta.json` via Drive/release (alongside `RemoteCLIP-ViT-B-32.pt` or `ml.search_index.ensure_weights`) so Member 1 & Member 3 have the `300`-entry semantic search index locally for the demo.
