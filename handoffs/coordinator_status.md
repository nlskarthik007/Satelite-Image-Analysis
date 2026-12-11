# Team Coordination Board (Maintained by Member 1)

**Last Updated:** 2026-12-11  
**Baseline `origin/main`:** `cfd15af` (PR #2 `feat/siamese-unet` and PR #3 `feat/search-geo` merged)  
**Active ML Integration Branch:** `feat/oscd-sentinel2` (`535ad57`)

---

## Current Project Status

| Workstream | Owner | Status | Latest Verified Result |
| :--- | :--- | :--- | :--- |
| **10 m Change Detection** | Member 1 (`feat/oscd-sentinel2`) | **Ready for merge + weights share** | 10 m OSCD-adapted `weights/siamese_unet.pth` (`F1=0.4164` on 10 OSCD test cities); live Whitefield STAC (`2019→2026`) returned `changed_area_sqm=3789236.94`, `confidence=0.849`, `85` GeoJSON features in `0.252s` CPU; `ml/tests` **10/10 OK**. |
| **Search & Geo Ops** | Member 2 (`feat/search-geo`) | **Merged in `cfd15af`, needs test alignment** | `geo_ops.py` + `ml/search_index.py` merged. `compute_registration_error` is now active and causing 3 mock assertions in `backend/tests/test_api.py` to fail on `main`. |
| **Backend API & STAC** | Member 3 (`feat/backend-api` / `main`) | **Merged in `cfd15af`, 3 test fixes needed** | Live STAC fetch + `/api/v1/comparisons` works end-to-end with new 10 m `weights/siamese_unet.pth`; 3 unit tests in `backend/tests/test_api.py` need `compute_registration_error` mock patches. |

---

## Active Action Items Assigned by Member 1

### For Member 2 (`feat/search-geo`)
1. Review `backend/app/services/geo_ops.py` (`compute_registration_error`) behavior on synthetic PNGs (`tile_stac_unit` in `backend/tests/test_api.py` triggered `> 5.0 px` on a solid white rectangle drawn over gray).
2. Confirm whether `data/tiles.faiss` + `data/tiles_meta.json` + `weights/RemoteCLIP-ViT-B-32.pt` are built and shareable for demo startup (`/api/v1/health` currently reports `remote_clip: false` until `data/remoteclip.faiss` / `tiles.faiss` is placed).
3. Coordinate with Member 3 on fixing `backend/tests/test_api.py`, then update `handoffs/member2.md` and comment on the GitHub coordination issue.

### For Member 3 (`feat/backend-api`)
1. Pull `feat/oscd-sentinel2` (once PR merges to `main`) and replace old LEVIR-CD+ `weights/siamese_unet.pth` with the new **10 m OSCD-adapted `weights/siamese_unet.pth`** (`55.05 MB`).
2. Patch `backend.app.main.geo_ops.compute_registration_error` in `backend/tests/test_api.py` for:
   - `test_comparisons_locked_schema_and_static_images` (currently gets `0.0845` instead of mock fallback `0.38`)
   - `test_comparison_error_gates` (currently gets `200` on `tile_misaligned` because its generated PNGs are identical instead of shifted `6.42 px`)
   - `test_stac_tile_fetch_and_comparison_pipeline` (currently gets `400` because phase cross-correlation on the synthetic bright rectangle reports `> 5.0 px`)
3. Re-run `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v` and confirm `6/6` pass, then update `handoffs/member3.md`.
