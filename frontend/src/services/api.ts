import axios, { AxiosError } from 'axios'
import { buildMockComparison, MOCK_SCENES } from '../data/mockData'
import type {
  BackendComparisonRequest,
  BackendComparisonResponse,
  BackendHealthResponse,
  BackendSearchRequest,
  BackendSearchResponse,
  BackendSearchResult,
  BoundingBox,
  ChangeFeature,
  ChangeFeatureCollection,
  ComparisonAnalysis,
  DataSourceMode,
  GeoJsonGeometry,
  SatelliteScene,
  SearchFilters,
} from '../types'

const DEFAULT_API_BASE_URL = 'http://localhost:8000'

export const apiClient = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE_URL,
  timeout: 15000,
  headers: {
    'Content-Type': 'application/json',
  },
})

export function getApiBaseUrl(): string {
  return apiClient.defaults.baseURL || DEFAULT_API_BASE_URL
}

function resolveBackendAssetUrl(url: string | null | undefined): string | null {
  if (!url) return null
  if (url.startsWith('http://') || url.startsWith('https://') || url.startsWith('data:')) {
    return url
  }
  const base = getApiBaseUrl().replace(/\/$/, '')
  return `${base}${url.startsWith('/') ? '' : '/'}${url}`
}

// ---------------------------------------------------------------------------
// Error Normalization
// ---------------------------------------------------------------------------

export function formatApiError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<{ detail?: string }>
    if (axiosErr.code === 'ECONNABORTED') {
      return `Request timed out while contacting ${getApiBaseUrl()}.`
    }
    if (!axiosErr.response) {
      return `Backend unavailable at ${getApiBaseUrl()}. Start FastAPI or switch to Mock Data mode.`
    }
    const status = axiosErr.response.status
    const detail = axiosErr.response.data?.detail
    if (status === 404) {
      return `Endpoint not implemented on backend yet (404 Not Found). Switch to Mock Data mode to continue.`
    }
    return detail ? `API error (${status}): ${detail}` : `API request failed with HTTP ${status}.`
  }
  if (error instanceof Error) {
    return error.message
  }
  return 'Unexpected error occurred while contacting the analysis service.'
}

// ---------------------------------------------------------------------------
// Temporary Contract Adapter Layer (Member 3 metadata isolation)
// ---------------------------------------------------------------------------

function parseBbox(raw: number[] | null | undefined): BoundingBox | null {
  if (!Array.isArray(raw) || raw.length !== 4) return null
  const nums = raw.map(Number)
  if (nums.some((n) => Number.isNaN(n))) return null
  return [nums[0], nums[1], nums[2], nums[3]]
}

function readString(obj: Record<string, unknown>, keys: string[]): string | null {
  for (const key of keys) {
    const val = obj[key]
    if (typeof val === 'string' && val.trim().length > 0) return val
  }
  return null
}

function readNumber(obj: Record<string, unknown>, keys: string[]): number | null {
  for (const key of keys) {
    const val = obj[key]
    if (typeof val === 'number' && Number.isFinite(val)) return val
  }
  return null
}

function readBoolean(obj: Record<string, unknown>, keys: string[]): boolean | null {
  for (const key of keys) {
    const val = obj[key]
    if (typeof val === 'boolean') return val
  }
  return null
}

/**
 * Adapts a raw BackendSearchResult (from backend/app/schemas.py) into SatelliteScene.
 * Update key aliases here once Member 3 finalizes the `metadata` JSON schema.
 */
export function adaptBackendSearchResult(raw: BackendSearchResult): SatelliteScene {
  const meta = raw.metadata ?? {}
  const rasterPath = readString(meta, ['raster_path', 'path', 'uri', 'file_path']) ?? raw.tile_id
  const rawImageUrl =
    raw.preview_url ??
    raw.before_image_url ??
    readString(meta, ['image_url', 'preview_url', 'rgb_url'])
  const imageUrl = resolveBackendAssetUrl(rawImageUrl)
  const thumbnailUrl = resolveBackendAssetUrl(readString(meta, ['thumbnail_url', 'thumb_url'])) ?? imageUrl

  return {
    id: raw.tile_id,
    locationKey: readString(meta, ['location_key', 'site_id', 'aoi_id']) ?? raw.tile_id,
    locationName: readString(meta, ['location_name', 'site_name', 'region']) ?? raw.tile_id,
    sensor: readString(meta, ['sensor', 'platform', 'satellite']) ?? 'Sentinel-2 L2A',
    acquisitionDate:
      raw.acquisition_date ??
      readString(meta, ['acquisition_date', 'date', 'timestamp']) ??
      'Unknown Date',
    cloudCoverPct:
      raw.cloud_cover ?? readNumber(meta, ['cloud_cover_pct', 'cloud_cover', 'clouds']),
    similarityScore: raw.score,
    bbox: parseBbox(raw.bbox),
    rasterPath,
    imageUrl,
    thumbnailUrl,
    crs: readString(meta, ['crs', 'epsg']) ?? 'EPSG:4326',
    tags: Array.isArray(meta.tags) ? meta.tags.filter((t): t is string => typeof t === 'string') : [],
    isMock: false,
  }
}

function isSupportedGeometry(raw: unknown): raw is GeoJsonGeometry {
  if (!raw || typeof raw !== 'object') return false
  const geom = raw as { type?: unknown; coordinates?: unknown }
  if (geom.type !== 'Polygon' && geom.type !== 'MultiPolygon') return false
  return Array.isArray(geom.coordinates)
}

export function validateAndNormalizeGeoJson(rawGeojson: unknown): {
  collection: ChangeFeatureCollection | null
  warning: string | null
} {
  if (!rawGeojson || typeof rawGeojson !== 'object') {
    return { collection: null, warning: 'GeoJSON payload is missing.' }
  }
  const candidate = rawGeojson as { type?: unknown; features?: unknown }
  if (candidate.type !== 'FeatureCollection' || !Array.isArray(candidate.features)) {
    return { collection: null, warning: 'Invalid GeoJSON: expected a FeatureCollection.' }
  }

  const validFeatures: ChangeFeature[] = []
  let skippedCount = 0

  candidate.features.forEach((item, index) => {
    if (!item || typeof item !== 'object') {
      skippedCount += 1
      return
    }
    const f = item as { id?: string | number; type?: unknown; geometry?: unknown; properties?: Record<string, unknown> }
    if (f.type !== 'Feature' || !isSupportedGeometry(f.geometry)) {
      skippedCount += 1
      return
    }
    const props = f.properties ?? {}
    const regionId =
      readString(props, ['region_id', 'regionId', 'id']) ??
      (f.id !== undefined ? String(f.id) : `REGION-${index + 1}`)

    validFeatures.push({
      type: 'Feature',
      id: f.id ?? regionId,
      geometry: f.geometry,
      properties: {
        regionId,
        classification: readString(props, ['classification', 'class_name', 'label', 'change_type']),
        confidence: readNumber(props, ['confidence', 'confidence_score', 'score', 'prob']),
        areaSqM: readNumber(props, ['area_sq_m', 'area_m2', 'areaSqM', 'area']),
        beforePreviewUrl: readString(props, ['before_preview_url', 'beforePreviewUrl', 't1_crop_url']),
        afterPreviewUrl: readString(props, ['after_preview_url', 'afterPreviewUrl', 't2_crop_url']),
        maskPreviewUrl: readString(props, ['mask_preview_url', 'maskPreviewUrl', 'mask_crop_url']),
        notes: readString(props, ['notes', 'description']),
      },
    })
  })

  if (validFeatures.length === 0 && candidate.features.length > 0) {
    return {
      collection: null,
      warning: 'GeoJSON contains no valid Polygon or MultiPolygon features.',
    }
  }

  return {
    collection: {
      type: 'FeatureCollection',
      features: validFeatures,
    },
    warning:
      skippedCount > 0
        ? `Skipped ${skippedCount} unsupported or malformed GeoJSON feature(s).`
        : null,
  }
}

/**
 * Adapts BackendComparisonResponse (from backend/app/schemas.py) into ComparisonAnalysis.
 */
export function adaptBackendComparisonResponse(
  raw: BackendComparisonResponse,
  t1Scene: SatelliteScene,
  t2Scene: SatelliteScene,
  threshold: number,
): ComparisonAnalysis {
  const meta = raw.metadata ?? {}
  const { collection, warning } = validateAndNormalizeGeoJson(raw.change_geojson ?? raw.geojson)

  const featureConfidences = (collection?.features ?? [])
    .map((f) => f.properties.confidence)
    .filter((c): c is number => c !== null)

  const derivedConfidence =
    featureConfidences.length > 0
      ? Number((featureConfidences.reduce((a, b) => a + b, 0) / featureConfidences.length).toFixed(2))
      : null

  return {
    id: raw.comparison_id ?? readString(meta, ['comparison_id', 'id']) ?? `cmp-${t1Scene.id}-${t2Scene.id}`,
    t1SceneId: t1Scene.id,
    t2SceneId: t2Scene.id,
    t1Date: t1Scene.acquisitionDate,
    t2Date: t2Scene.acquisitionDate,
    t1ImageUrl:
      resolveBackendAssetUrl(raw.before_image_url ?? readString(meta, ['t1_image_url', 'before_url'])) ??
      t1Scene.imageUrl,
    t2ImageUrl:
      resolveBackendAssetUrl(raw.after_image_url ?? readString(meta, ['t2_image_url', 'after_url'])) ??
      t2Scene.imageUrl,
    maskOverlayUrl: resolveBackendAssetUrl(
      raw.mask_image_url ?? readString(meta, ['mask_overlay_url', 'mask_url']),
    ),
    bounds: parseBbox(meta.bbox as number[] | null | undefined) ?? t2Scene.bbox ?? t1Scene.bbox,
    changedAreaSqM: raw.changed_area_sqm ?? raw.changed_area_sq_m ?? null,
    registrationErrorPx:
      raw.registration_error_px ??
      readNumber(meta, ['registration_error_px', 'registration_error', 'reg_err_px']),
    confidenceScore:
      raw.confidence ??
      readNumber(meta, ['confidence_score', 'mean_confidence']) ??
      derivedConfidence,
    crsMatch: readBoolean(meta, ['crs_match', 'crs_compatible']) ?? true,
    thresholdUsed: threshold,
    geojson: collection,
    geojsonWarning: warning,
    isMock: false,
  }
}

// ---------------------------------------------------------------------------
// Spatial & Mock Filtering Helpers
// ---------------------------------------------------------------------------

export function bboxesIntersect(a: BoundingBox, b: BoundingBox): boolean {
  const [aMinLon, aMinLat, aMaxLon, aMaxLat] = a
  const [bMinLon, bMinLat, bMaxLon, bMaxLat] = b
  return aMinLon <= bMaxLon && aMaxLon >= bMinLon && aMinLat <= bMaxLat && aMaxLat >= bMinLat
}

function filterMockScenes(filters: SearchFilters): SatelliteScene[] {
  const query = filters.query.trim().toLowerCase()
  const tokens = query.split(/\s+/).filter(Boolean)

  const scored = MOCK_SCENES.map((scene) => {
    const haystack = [
      scene.id,
      scene.locationName,
      scene.sensor,
      ...scene.tags,
    ]
      .join(' ')
      .toLowerCase()

    let matchBoost = 0
    if (tokens.length === 0) {
      matchBoost = 1
    } else {
      for (const token of tokens) {
        if (haystack.includes(token)) {
          matchBoost += 1
        }
      }
    }

    return {
      scene: {
        ...scene,
        similarityScore:
          tokens.length === 0
            ? scene.similarityScore
            : Math.min(0.99, Number((scene.similarityScore * 0.55 + (matchBoost / tokens.length) * 0.44).toFixed(2))),
      },
      matched: tokens.length === 0 || matchBoost > 0,
    }
  })

  return scored
    .filter(({ matched }) => matched)
    .map(({ scene }) => scene)
    .filter((scene) => {
      if (filters.startDate && scene.acquisitionDate < filters.startDate) return false
      if (filters.endDate && scene.acquisitionDate > filters.endDate) return false
      if (filters.aoiEnabled && scene.bbox && !bboxesIntersect(scene.bbox, filters.aoiBbox)) {
        return false
      }
      return true
    })
    .sort((a, b) => b.similarityScore - a.similarityScore)
    .slice(0, filters.topK)
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

// ---------------------------------------------------------------------------
// Public API Service Functions
// ---------------------------------------------------------------------------

export async function checkBackendHealth(): Promise<{ ok: boolean; statusText: string }> {
  try {
    const res = await apiClient.get<BackendHealthResponse>('/api/v1/health')
    return {
      ok: res.data?.status === 'ok',
      statusText: res.data?.status ?? 'unknown',
    }
  } catch (err) {
    return {
      ok: false,
      statusText: formatApiError(err),
    }
  }
}

export async function searchScenes(
  filters: SearchFilters,
  mode: DataSourceMode,
): Promise<SatelliteScene[]> {
  if (mode === 'mock') {
    await delay(180)
    return filterMockScenes(filters)
  }

  const payload: BackendSearchRequest = {
    query: filters.query.trim() || 'satellite scene',
    bbox: filters.aoiEnabled ? filters.aoiBbox : null,
    date_from: filters.startDate || null,
    date_to: filters.endDate || null,
    top_k: filters.topK,
  }

  const response = await apiClient.post<BackendSearchResponse | BackendSearchResult[]>(
    '/api/v1/search',
    payload,
  )
  const rawResults = Array.isArray(response.data) ? response.data : (response.data?.results ?? [])
  const adapted = rawResults.map(adaptBackendSearchResult)

  // Client-side date/AOI filter fallback until backend search schema supports them directly.
  return adapted.filter((scene) => {
    if (filters.startDate && scene.acquisitionDate !== 'Unknown Date' && scene.acquisitionDate < filters.startDate) {
      return false
    }
    if (filters.endDate && scene.acquisitionDate !== 'Unknown Date' && scene.acquisitionDate > filters.endDate) {
      return false
    }
    if (filters.aoiEnabled && scene.bbox && !bboxesIntersect(scene.bbox, filters.aoiBbox)) {
      return false
    }
    return true
  })
}

export async function runComparison(
  t1Scene: SatelliteScene,
  t2Scene: SatelliteScene,
  threshold: number,
  mode: DataSourceMode,
): Promise<ComparisonAnalysis> {
  if (mode === 'mock') {
    await delay(220)
    return buildMockComparison(t1Scene, t2Scene, threshold)
  }

  const payload: BackendComparisonRequest =
    t1Scene.id === t2Scene.id
      ? { tile_id: t1Scene.id, threshold }
      : { scene_a_id: t1Scene.id, scene_b_id: t2Scene.id, threshold }

  const response = await apiClient.post<BackendComparisonResponse>('/api/v1/comparisons', payload)
  return adaptBackendComparisonResponse(response.data, t1Scene, t2Scene, threshold)
}
