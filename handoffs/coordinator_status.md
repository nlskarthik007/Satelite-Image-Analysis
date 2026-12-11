# Team Coordination Board (Maintained by Member 1)

**Last Updated:** 2026-12-12  
**Baseline `origin/main`:** `5d124e6` (includes Member 3's vegetation/infra analysis, 1-click tile selection, and 1–10 km tile range)  
**Open PRs:** None (`0` open)  
**GitHub Coordination Issue:** `#5` (`TS_sat Integration Coordination Board`, open)

---

## Current Project Status

| Workstream | Owner | Status | Latest Verified Result |
| :--- | :--- | :--- | :--- |
| **10 m Binary Change Detection** | Member 1 (`feat/oscd-sentinel2`) | **Merged & Verified** | 10 m OSCD-adapted `weights/siamese_unet.pth` (`57,722,221` bytes); `ml/tests`: **10/10 OK** (`37.991s`). |
| **SECOND Semantic Change Detection** | Member 1 (`feat/oscd-sentinel2`) | **Trained & Verified Locally** | `weights/second_siamese_unet.pth` (`70,668,695` bytes, warm-started from OSCD `siamese_unet.pth`): Val `SCD=0.4215`, `F1=0.7151`, `Sem_mIoU=0.3637` (tuned threshold `0.35`); Test `SCD=0.3842`, `F1=0.6894`. Live Sentinel-2 pair (`2.717s` CPU): `6,995` changed px, `0.7836` confidence, semantic transitions active. |
| **Search & Geo Ops** | Member 2 (`feat/search-geo`) | **Merged & Verified** | `data/tiles.faiss` (`300` entries) + `data/tiles_meta.json` verified locally (`/api/v1/health` reports `remote_clip: true`, `indexed_tiles_count: 300`). |
| **Backend API & Frontend** | Member 3 (`main`) | **Merged & Verified** | `backend/tests`: **7/7 OK** (`2.012s`). Ready to optionally wire `weights/second_siamese_unet.pth` via `ml.infer_cd.predict_change_detailed()`. |

---

## SECOND Semantic Model Integration Contract (For Member 3)

- **Weights file (distributed directly / Drive, gitignored):** `weights/second_siamese_unet.pth` (`70,668,695` bytes)
- **Inference call (`ml/infer_cd.py`):**
  ```python
  from ml.infer_cd import predict_change_detailed

  out = predict_change_detailed(
      img_a_path=t1_path,
      img_b_path=t2_path,
      weights_path="weights/second_siamese_unet.pth",
  )
  # Includes all predict_change() keys ("binary_mask", "prob_map", "confidence")
  # PLUS:
  # - out["transitions"]: dict[str, int]  (e.g. {"non_veg_ground -> building": 1700, "low_vegetation -> building": 429, ...})
  # - out["semantic_from"]: np.ndarray (H, W) uint8
  # - out["semantic_to"]: np.ndarray (H, W) uint8
  ```
- **Note:** Keep `weights/siamese_unet.pth` as the default binary 10 m change detector, and use `weights/second_siamese_unet.pth` when present (e.g. optional `transitions` field in `ComparisonResponse` / InspectorPanel).
