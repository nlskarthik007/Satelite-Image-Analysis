# Satellite Image Search & Change Analysis (`sat_TS`)

A full-stack geospatial AI workstation for searching live Sentinel-2 L2A satellite imagery worldwide, detecting bi-temporal surface changes with Siamese U-Net models, analyzing vegetation vs. infrastructure impact, and exporting printable PDF change reports.

> See [docs/sat_TS_Active_Architecture.pdf](docs/sat_TS_Active_Architecture.pdf) for an illustrated step-by-step runtime architecture overview.

---

## Key Features

- **Global Natural-Language & Spatial Search**
  - Search any city, landmark, raw coordinates (`lat, lon`), or natural-language query (e.g., `"vegetation loss near hyderabad between 2023 and 2024"`, `"cloud-free bangalore 2024"`).
  - **OpenStreetMap Nominatim** geocoding + parallel **Earth Search STAC API** (`sentinel-2-l2a`) Cloud-Optimized GeoTIFF cropping (`1–10 km` customizable tile span at 10 m Sentinel-2 GSD).
  - Filter by acquisition date range (`Quick dates` presets), maximum cloud cover (`10%`, `25%`, `50%`, `Any`), and Area of Interest (`AOI`), or use **1-click Pick Tile** directly on the map.
- **Bi-Temporal Deep Learning Change Detection**
  - **Binary 10 m Change Detector:** ResNet-18 `SiameseUNet` (`weights/siamese_unet.pth`, OSCD 10 m adapted) via `ml/infer_cd.py` with result caching and encoder-SSIM fallback.
  - **Semantic Land-Cover Transitions (SECOND):** Optional `SemanticSiameseUNet` (`weights/second_siamese_unet.pth`) providing `"from -> to"` pixel transition breakdowns (e.g., `non_veg_ground -> building`, `tree -> building`).
- **Geospatial Quality Gates & Land-Cover Analytics**
  - Automated CRS compatibility check (`geo_ops.check_crs_match`) and sub-pixel phase-correlation alignment gate (`geo_ops.compute_registration_error`, rejecting offsets `> 5.0 px`).
  - Pixel and region-level breakdown into **Infrastructure / Built-up**, **Vegetation Loss**, **Vegetation Growth**, and **Other Surface Change**, exported as `EPSG:4326` GeoJSON and color-coded mask PNGs.
- **Interactive Workstation UI & Print PDF Export**
  - Built with React, TypeScript, Tailwind CSS, and Leaflet featuring **Map**, **Swipe Compare**, and **Side-by-Side** modes, collapsible sidebars, live confidence-threshold filtering, and 1-click **Print PDF** report generation.

---

## Architecture & Repository Layout

```text
sat_TS/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI server, query decoder, STAC/comparison orchestration
│   │   ├── schemas.py               # Pydantic request/response contracts
│   │   └── services/
│   │       ├── geo_ops.py           # CRS checks, phase correlation alignment, Veg/Infra GeoJSON
│   │       └── stac_fetcher.py      # Nominatim geocoder + parallel Earth Search STAC COG fetcher
│   ├── tests/
│   │   └── test_api.py              # API, STAC, NL query, and land-cover classification tests
│   └── requirements.txt
├── ml/
│   ├── model.py                     # SiameseUNet & SemanticSiameseUNet architectures
│   ├── infer_cd.py                  # Cached binary & detailed semantic change inference
│   ├── train_cd.py                  # Binary change detection training script
│   ├── train_scd.py                 # SECOND semantic change detection training script
│   └── tests/
│       └── test_cd.py               # Model and training/inference contract tests
├── frontend/
│   └── src/
│       ├── App.tsx                  # Workspace state, AbortController requests, panel toggles
│       ├── components/
│       │   ├── SearchPanel.tsx      # NL/coord search, date/cloud/tile filters, Before/After pair
│       │   ├── MapViewport.tsx      # Leaflet map, 1-click Pick Tile, category-colored GeoJSON
│       │   ├── InspectorPanel.tsx   # Previews, Veg/Infra breakdown, SECOND transitions, regions
│       │   └── SwipeCompare.tsx     # Interactive Before/After split-slider comparison view
│       ├── services/api.ts          # Typed Axios API client & response adapters
│       └── utils/
│           ├── geo.ts               # Bounding box, zoom guidance, and area formatting helpers
│           └── reportPrint.ts       # Printable A4 Change Analysis PDF report generator
├── docs/
│   └── sat_TS_Active_Architecture.pdf
├── data/                            # Local cached previews, outputs, STAC manifests (gitignored)
└── weights/                         # Model checkpoints: siamese_unet.pth, second_siamese_unet.pth (gitignored)
```

---

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service status, loaded model flags (`siamese_unet`, `second_siamese_unet`), and catalog count |
| `POST` | `/api/v1/search` | Search scenes via NL query, place name, coordinates, date range, cloud limit, or AOI bbox |
| `POST` | `/api/v1/tiles/fetch` | Fetch a Sentinel-2 Before/After pair from Earth Search STAC for a given bbox & dates |
| `POST` | `/api/v1/comparisons` | Run CRS/alignment gates, Siamese U-Net inference, SECOND transitions, and GeoJSON export |

---

## Setup & Running Locally

> **Note on Model Weights:** Model checkpoints (`weights/*.pth`) are excluded from Git. Place `siamese_unet.pth` (and optionally `second_siamese_unet.pth`) inside `weights/` before running comparisons.

### 1. Backend (FastAPI)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install --upgrade pip
pip install -r backend/requirements.txt

uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

API docs will be available at `http://127.0.0.1:8000/docs`.

### 2. Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173` in your browser.

---

## Verification & Tests

```powershell
# Backend API & geospatial integration tests
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v

# ML model & inference tests
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests -v

# Frontend TypeScript check & production build
cd frontend
npm run build
```
