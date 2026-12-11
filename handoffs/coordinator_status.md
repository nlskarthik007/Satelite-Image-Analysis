# Team Coordination Board (Maintained by Member 1)

**Last Updated:** 2026-12-12  
**Baseline `origin/main`:** `bd773a8` (PR #4 `feat/oscd-sentinel2` merged; includes `558e180` and `c369043` backend/test fixes)  
**Open PRs:** None (`0` open)  
**GitHub Coordination Issue:** `#5` (`TS_sat Integration Coordination Board`, open, `2` comments — awaiting Member 2 & Member 3 replies)

---

## Current Project Status

| Workstream | Owner | Status | Latest Verified Result |
| :--- | :--- | :--- | :--- |
| **10 m Change Detection** | Member 1 (`feat/oscd-sentinel2`) | **Merged in `bd773a8` (PR #4)** | 10 m OSCD-adapted `weights/siamese_unet.pth` (`F1=0.4164` on 10 OSCD test cities); `ml/tests`: **10/10 OK** (`32.778s`). |
| **Search & Geo Ops** | Member 2 (`feat/search-geo`) | **Geo Ops OK; Search Index needs fix** | `tests/test_geo_ops.py`: **4/4 PASSED**; `tests/test_search_index.py`: **2 FAILED** (`test_build_and_query_search_index`, `test_weights_actually_modify_parameters`) because `_find_weights()` falls back to `weights/*.pth` (`levir_siamese_unet.pth`) when `weights/RemoteCLIP-ViT-B-32.pt` is absent. |
| **Backend API & STAC** | Member 3 (`feat/backend-api` / `main`) | **Merged in `c369043`/`558e180`; tests passing** | `backend/tests`: **5/5 OK** (`1.223s`) on `origin/main` (`bd773a8`). |

---

## Active Action Items Assigned by Member 1

### For Member 2 (`feat/search-geo`)
1. Fix `_find_weights()` in `tests/test_search_index.py` (so it does not fall back to non-RemoteCLIP `weights/*.pth` checkpoints like `levir_siamese_unet.pth` or `siamese_unet.pth` when `weights/RemoteCLIP-ViT-B-32.pt` is absent).
2. Confirm whether `data/tiles.faiss` + `data/tiles_meta.json` + `weights/RemoteCLIP-ViT-B-32.pt` are built and shareable for demo startup, and verify `.\.venv\Scripts\python.exe -m pytest tests/ -v` passes.
3. Update `handoffs/member2.md` and post a status reply on GitHub Issue `#5`.

### For Member 3 (`feat/backend-api`)
1. Confirm your local `weights/siamese_unet.pth` is the 10 m OSCD-adapted checkpoint (`55.05 MB`) after pulling `origin/main` (`bd773a8`).
2. Update `handoffs/member3.md` and post a status reply on GitHub Issue `#5`.
