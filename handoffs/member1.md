# Handoff: Member 1 (AI/ML Change Detection & Coordinator)

- **Branch:** `feat/oscd-sentinel2` (`535ad57`, rebased cleanly on `origin/main` `cfd15af`)
- **Status:** Ready for PR to `main`

## What Was Delivered
1. **10 m Sentinel-2 Adaptation (`ml/train_cd.py`):**
   - Added `blanchon/OSCD_RGB` 10 m Sentinel-2 support (`--dataset oscd`, `--download-oscd`, `--stride`, `--pos-weight`, `--init-weights`).
   - Fine-tuned `SiameseUNet` from LEVIR-CD+ weights on 10 m `OSCD_RGB` (`12` train / `2` val / `10` held-out test cities):
     - Held-out OSCD test (`69` patches): `IoU = 0.2630`, `F1 = 0.4164`, `Precision = 0.4354`, `Recall = 0.3990`.
2. **Inference & Uncertainty (`ml/infer_cd.py`):**
   - `predict_change(img_a_path, img_b_path, weights_path=..., threshold=...)` preserves the exact `{"binary_mask", "prob_map", "confidence"}` contract.
   - `predict_change_detailed()` adds flip-TTA uncertainty (`tta_uncertainty`), `confidence_reasons`, and classical RGB baseline comparison (`plain_diff_mask`, `baseline_agreement`).
3. **SECOND Extension Code (`ml/model.py`, `ml/train_scd.py`):**
   - `SemanticSiameseUNet` and `train_scd.py` implemented and smoke-tested (no trained `second_siamese_unet.pth` checkpoint yet; keep using 10 m OSCD `siamese_unet.pth` for `main`'s STAC tiles).

## Verified Integration Checks
- `.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -v`: **10/10 OK** (`30.84s`).
- Live FastAPI `POST /api/v1/comparisons` on Whitefield East Bengaluru STAC (`2019-03-30` → `2026-03-10`, `threshold=0.5`):
  - `changed_area_sqm`: `3789236.94`
  - `confidence`: `0.849`
  - `change_geojson.features`: `85`
  - Warm CPU inference: `0.252s`

## Weights Delivery
- Updated 10 m `weights/siamese_unet.pth` (`55.05 MB`) is shared separately (not committed to Git). Place it at `TS_sat/weights/siamese_unet.pth`.
