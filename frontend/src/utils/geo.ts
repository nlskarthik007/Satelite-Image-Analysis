import type { BoundingBox, GeoJsonGeometry, LeafletBoundsTuple } from '../types'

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
