/**
 * Frontend domain types and temporary backend contract adapters.
 *
 * Backend contract references (see backend/app/schemas.py):
 * - SearchRequest: { query: string, top_k?: number }
 * - SearchResult: { tile_id: string, score: number, bbox: number[] | null, metadata: Record<string, unknown> }
 * - ComparisonRequest: { t1_path: string, t2_path: string, threshold?: number }
 * - ComparisonResponse: { geojson: Record<string, unknown>, changed_area_sq_m: number | null, metadata: Record<string, unknown> }
 *
 * Because Member 3's exact `metadata` keys are not finalized yet, frontend-specific
 * metadata fields are typed explicitly below and isolated in services/api.ts adapters.
 */

export type WorkspaceViewMode = 'map' | 'swipe' | 'split'

export type BasemapMode = 'satellite' | 'dark'

/** Geographic bounding box in [minLon, minLat, maxLon, maxLat] (WGS84 / EPSG:4326). */
export type BoundingBox = [number, number, number, number]

/** Leaflet LatLngBoundsTuple: [[south, west], [north, east]]. */
export type LeafletBoundsTuple = [[number, number], [number, number]]

// ---------------------------------------------------------------------------
// Raw Backend Schemas (matching backend/app/schemas.py)
// ---------------------------------------------------------------------------

export interface BackendSearchRequest {
  query: string
  bbox?: number[] | null
  date_from?: string | null
  date_to?: string | null
  max_cloud_cover?: number | null
  span_km?: number | null
  top_k?: number
}

export interface BackendSearchResult {
  tile_id: string
  score: number
  acquisition_date?: string | null
  cloud_cover?: number | null
  bbox: number[] | null
  preview_url?: string | null
  before_image_url?: string | null
  after_image_url?: string | null
  metadata: Record<string, unknown>
}

export interface BackendSearchResponse {
  query: string
  total: number
  results: BackendSearchResult[]
}

export interface BackendComparisonRequest {
  tile_id?: string | null
  scene_a_id?: string | null
  scene_b_id?: string | null
  threshold?: number
}

export interface BackendComparisonResponse {
  comparison_id?: string
  registration_error_px?: number
  changed_area_sqm?: number | null
  changed_area_sq_m?: number | null
  confidence?: number | null
  before_image_url?: string | null
  after_image_url?: string | null
  mask_image_url?: string | null
  change_geojson?: Record<string, unknown>
  geojson?: Record<string, unknown>
  semantic_transitions?: Record<string, number>
  metadata?: Record<string, unknown>
}

export interface BackendHealthResponse {
  status: string
  models?: Record<string, boolean>
  indexed_tiles_count?: number
}

// ---------------------------------------------------------------------------
// Frontend Domain Types (Adapter-Isolated)
// ---------------------------------------------------------------------------

/**
 * Normalized satellite scene item used across SearchPanel, MapViewport, and SwipeCompare.
 */
export interface SatelliteScene {
  id: string
  /** Pair/location group key used to link multi-temporal scenes over the same footprint. */
  locationKey: string
  locationName: string
  sensor: string
  acquisitionDate: string // ISO YYYY-MM-DD
  cloudCoverPct: number | null
  similarityScore: number // 0..1
  bbox: BoundingBox | null
  /** Path or URI passed to POST /api/v1/comparisons as t1_path / t2_path. */
  rasterPath: string
  /** Displayable web image URL or data URI for thumbnails, ImageOverlay, and SwipeCompare. */
  imageUrl: string | null
  thumbnailUrl: string | null
  crs: string | null
  tags: string[]
}

export interface SearchFilters {
  query: string
  startDate: string
  endDate: string
  maxCloudCover: number
  tileSpanKm: number
  aoiEnabled: boolean
  aoiBbox: BoundingBox
  topK: number
}

export type ChangeCategory =
  | 'infrastructure'
  | 'vegetation_loss'
  | 'vegetation_gain'
  | 'surface_change'

export interface ChangeRegionProperties {
  regionId: string
  category: ChangeCategory | null
  classification: string | null
  confidence: number | null
  areaSqM: number | null
  vegDelta: number | null
  infraDelta: number | null
  beforePreviewUrl: string | null
  afterPreviewUrl: string | null
  maskPreviewUrl: string | null
  notes?: string | null
}

export type GeoJsonGeometry =
  | {
      type: 'Polygon'
      coordinates: number[][][]
    }
  | {
      type: 'MultiPolygon'
      coordinates: number[][][][]
    }

export interface ChangeFeature {
  type: 'Feature'
  id?: string | number
  geometry: GeoJsonGeometry
  properties: ChangeRegionProperties
}

export interface ChangeFeatureCollection {
  type: 'FeatureCollection'
  features: ChangeFeature[]
}

export interface ComparisonAnalysis {
  id: string
  t1SceneId: string
  t2SceneId: string
  t1Date: string | null
  t2Date: string | null
  t1ImageUrl: string | null
  t2ImageUrl: string | null
  maskOverlayUrl: string | null
  bounds: BoundingBox | null
  changedAreaSqM: number | null
  registrationErrorPx: number | null
  confidenceScore: number | null
  crsMatch: boolean | null
  thresholdUsed: number
  geojson: ChangeFeatureCollection | null
  geojsonWarning: string | null
  semanticTransitions: Record<string, number>
}

export interface ApiRequestState {
  loading: boolean
  error: string | null
}
