# Satellite Image Search and Change Analysis

A geospatial AI platform for semantic satellite imagery search and bi-temporal change detection.

## Module Overview

1. **ML & Change Detection (`ml/`)**
   - Siamese U-Net architecture (`SiameseUNet`) for pixel-level bi-temporal change detection.
   - Training and inference pipelines (`train_cd.py`, `infer_cd.py`).
   - RemoteCLIP + FAISS semantic embedding index (`search_index.py`) for natural-language satellite tile retrieval.

2. **Backend API (`backend/`)**
   - FastAPI service (`backend/app/main.py`) exposing health, search, and change-analysis endpoints.
   - Pydantic schemas (`backend/app/schemas.py`) for request/response validation.
   - Geospatial & search services (`backend/app/services/`) for CRS verification, registration error checks, mask-to-GeoJSON conversion, and vector search.

3. **Frontend UI (`frontend/`)**
   - React + TypeScript + Vite + Tailwind CSS application.
   - Interactive Leaflet map workspace with a left search sidebar, center map container, and right inspector panel.

4. **Data & Weights (`data/`, `weights/`)**
   - Local storage for satellite imagery (`.tif`/`.tiff`), vector indices (`.faiss`), and model checkpoints (`.pth`), ignored by Git.

## Setup Instructions

### Backend & ML
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install --upgrade pip
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```
