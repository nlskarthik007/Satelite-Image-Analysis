---
description: Multi-laptop Antigravity team coordination rules and locked integration contracts for TS_sat.
---

# TS_sat Team Coordination Rules (3-Laptop Setup)

This repository (`nlskarthik007/TS_sat`) is built across three Antigravity IDE laptops coordinating via GitHub (branches, PRs, Issues via GitHub MCP, and `handoffs/`):

## 1. Roles, Branches & File Ownership

| Role | Active Branch | Owned Files | Coordination Responsibility |
| :--- | :--- | :--- | :--- |
| **Member 1 (ML & Integration Coordinator)** | `feat/oscd-sentinel2` (PR to `main`) | `ml/model.py`, `ml/train_cd.py`, `ml/train_scd.py`, `ml/infer_cd.py`, `ml/tests/`, `handoffs/coordinator_status.md`, `handoffs/member1.md` | Owns change-detection models/weights **and** coordinates integration across Member 2 and Member 3 via GitHub Issues/PRs and `handoffs/`. |
| **Member 2 (Search & Geo)** | `feat/search-geo` | `ml/search_index.py`, `backend/app/services/geo_ops.py`, `backend/app/services/search_service.py`, `tests/test_geo_ops.py`, `tests/test_search_index.py`, `handoffs/member2.md` | Owns RemoteCLIP + FAISS search and geospatial ops (`check_crs_match`, `compute_registration_error`, `mask_to_geojson`). |
| **Member 3 (Backend API)** | `feat/backend-api` | `backend/app/main.py`, `backend/app/schemas.py`, `backend/app/services/stac_fetcher.py`, `backend/tests/`, `handoffs/member3.md` | Owns FastAPI endpoints, STAC fetching, schemas, static PNG serving, and API integration tests. |

- **Strict rule:** Never edit another member's owned files without opening/agreeing on a GitHub coordination issue first.
- **No large binaries in Git:** Never commit datasets (`data/`) or model weights (`weights/*.pth`, `weights/*.pt`). Distribute `weights/siamese_unet.pth` via Google Drive / GitHub Release.

## 2. Locked Integration Contracts

1. **ML Inference (`ml/infer_cd.py`):**
   ```python
   predict_change(
       img_a_path: str | Path,
       img_b_path: str | Path,
       weights_path: str | Path | float | None = None,
       threshold: float | None = None,
   ) -> dict[str, Any]
   # Returns:
   # {
   #   "binary_mask": np.ndarray (H, W) uint8 {0, 1},
   #   "prob_map": np.ndarray (H, W) float32 [0.0, 1.0],
   #   "confidence": float,
   # }
   ```
   - Live `main` feeds `256×256` `uint8` RGB PNGs cropped from 10 m Sentinel-2 L2A `TCI.tif` (`visual` asset).
   - `weights/siamese_unet.pth` must be fine-tuned for 10 m Sentinel-2 (`OSCD_RGB`).

2. **Geo Ops (`backend/app/services/geo_ops.py`):**
   - `check_crs_match(t1_path, t2_path) -> bool`
   - `compute_registration_error(t1_path, t2_path) -> float | dict` (`> 5.0 px` triggers HTTP `400` in `backend/app/main.py`)
   - `mask_to_geojson(mask, transform, crs="EPSG:4326") -> dict` (must accept `(H, W)` `uint8` `{0, 1}` array)

3. **Backend API (`backend/app/main.py`):**
   - `GET /api/v1/health`, `POST /api/v1/search`, `POST /api/v1/tiles/fetch`, `POST /api/v1/comparisons`

## 3. Communication Protocol Across Laptops

- **GitHub MCP Server (`github`):** Use the configured `github` MCP tools to read/create/comment on coordination Issues and Pull Requests on `nlskarthik007/TS_sat`.
- **Per-member handoff files:** Each member updates only their own `handoffs/memberX.md` file (avoiding merge conflicts). Member 1 updates `handoffs/coordinator_status.md`.
- **Cross-branch inspection without switching branches:** Always run `git fetch --all --prune` and inspect teammate branches with `git show origin/<branch>:<path>` rather than checking out their branch.
- **Verification before every push:**
  - Member 1: `.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -v`
  - Member 2: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
  - Member 3: `.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`
