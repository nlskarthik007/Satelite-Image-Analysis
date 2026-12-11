import type { BoundingBox, GeoJsonGeometry, LeafletBoundsTuple } from '../types'

export const MIN_TILE_SPAN_KM = 1.0
export const MAX_TILE_SPAN_KM = 10.0
export const RECOMMENDED_TILE_SPAN_KM = 2.5
export const DEFAULT_MAP_ZOOM = 13
export const TILE_SPAN_PRESETS_KM = [1.0, 2.5, 5.0, 10.0] as const

export function clampTileSpanKm(spanKm: number): number {
  const clamped = Math.max(MIN_TILE_SPAN_KM, Math.min(MAX_TILE_SPAN_KM, spanKm))
  return Number(clamped.toFixed(1))
}

/** Estimate square pixel dimension at 10 m/px Sentinel-2 GSD (multiple of 32, 128..1024). */
export function estimateTilePixels(spanKm: number): number {
  const raw = clampTileSpanKm(spanKm) * 100
  const rounded = Math.round(raw / 32) * 32
  return Math.max(128, Math.min(1024, rounded))
}

export function getRecommendedZoomForSpan(spanKm: number): {
  target: number
  min: number
  max: number
} {
  if (spanKm <= 1.5) return { target: 14, min: 13, max: 15 }
  if (spanKm <= 3.5) return { target: 13, min: 12, max: 14 }
  if (spanKm <= 6.5) return { target: 12, min: 11, max: 13 }
  return { target: 11, min: 10, max: 12 }
}

/** Build a roughly square WGS84 [minLon, minLat, maxLon, maxLat] box of spanKm x spanKm. */
export function buildSquareBboxFromSpan(
  lat: number,
  lng: number,
  spanKm: number,
): BoundingBox {
  const clamped = clampTileSpanKm(spanKm)
  const halfLatDeg = clamped / 2 / 111.32
  const cosLat = Math.max(0.2, Math.cos((lat * Math.PI) / 180))
  const halfLonDeg = clamped / 2 / (111.32 * cosLat)
  return [
    Number(Math.max(-180, lng - halfLonDeg).toFixed(4)),
    Number(Math.max(-90, lat - halfLatDeg).toFixed(4)),
    Number(Math.min(180, lng + halfLonDeg).toFixed(4)),
    Number(Math.min(90, lat + halfLatDeg).toFixed(4)),
  ]
}

/** Convert [minLon, minLat, maxLon, maxLat] -> Leaflet [[south, west], [north, east]]. */
export function bboxToLeafletBounds(bbox: BoundingBox): LeafletBoundsTuple {
  const [minLon, minLat, maxLon, maxLat] = bbox
  return [
    [minLat, minLon],
    [maxLat, maxLon],
  ]
}

export function formatBboxShort(bbox: BoundingBox | null): string {
  if (!bbox) return 'Bounds unavailable'
  const [minLon, minLat, maxLon, maxLat] = bbox
  const centerLat = ((minLat + maxLat) / 2).toFixed(3)
  const centerLon = ((minLon + maxLon) / 2).toFixed(3)
  return `${centerLat}°N, ${centerLon}°E`
}

export function formatBboxDetailed(bbox: BoundingBox | null): string {
  if (!bbox) return '—'
  return `[${bbox.map((v) => v.toFixed(3)).join(', ')}]`
}

export function formatAreaSqM(areaSqM: number | null): string {
  if (areaSqM === null || Number.isNaN(areaSqM)) return 'Unavailable'
  if (areaSqM >= 1_000_000) {
    return `${(areaSqM / 1_000_000).toFixed(2)} km²`
  }
  return `${Math.round(areaSqM).toLocaleString()} m²`
}

export function getGeometryBounds(geometry: GeoJsonGeometry): LeafletBoundsTuple | null {
  const rings =
    geometry.type === 'Polygon'
      ? geometry.coordinates
      : geometry.coordinates.flat()

  const coords = rings.flat()
  if (coords.length === 0) return null

  let minLon = Infinity
  let minLat = Infinity
  let maxLon = -Infinity
  let maxLat = -Infinity

  for (const [lon, lat] of coords) {
    if (lon < minLon) minLon = lon
    if (lat < minLat) minLat = lat
    if (lon > maxLon) maxLon = lon
    if (lat > maxLat) maxLat = lat
  }

  return [
    [minLat, minLon],
    [maxLat, maxLon],
  ]
}
