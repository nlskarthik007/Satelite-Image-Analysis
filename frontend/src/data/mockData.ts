/**
 * MOCK DATA MODULE — For frontend development while backend endpoints are pending.
 *
 * All scenes, GeoJSON polygons, imagery URLs, and comparison metrics in this file
 * are synthetic mock datasets generated for UI/UX verification without the backend.
 * Replace or bypass via the Mock / Live mode toggle once Member 2 & 3 endpoints are ready.
 */

import type {
  BoundingBox,
  ChangeFeature,
  ComparisonAnalysis,
  SatelliteScene,
} from '../types'
import { buildMockScenePairAssets } from './mockTileGraphics'

export const EXAMPLE_SEARCH_QUERIES = [
  'built-up areas',
  'urban expansion',
  'water bodies',
  'industrial logistics',
  'vegetation clearing',
] as const

/** Default AOI bounding box centered on Bengaluru Outer Ring study corridor [minLon, minLat, maxLon, maxLat]. */
export const DEFAULT_AOI_BBOX: BoundingBox = [77.62, 12.88, 77.78, 13.02]

// ---------------------------------------------------------------------------
// Synthetic Study Areas & Bi-Temporal Polygon Definitions
// ---------------------------------------------------------------------------

const BENGALURU_BBOX: BoundingBox = [77.66, 12.91, 77.74, 12.97]
const BENGALURU_SHAPES = [
  {
    id: 'CHG-BLR-01',
    kind: 'building' as const,
    classification: 'Commercial Building Footprint',
    confidence: 0.94,
    areaSqM: 18450,
    notes: 'High-reflectance multi-wing commercial structure constructed over bare parcel.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [77.696, 12.955],
          [77.711, 12.955],
          [77.711, 12.944],
          [77.696, 12.944],
          [77.696, 12.955],
        ],
      ],
    },
  },
  {
    id: 'CHG-BLR-02',
    kind: 'building' as const,
    classification: 'Residential Urban Expansion',
    confidence: 0.87,
    areaSqM: 14200,
    notes: 'Dense residential blocks along arterial feeder road.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [77.702, 12.936],
          [77.718, 12.936],
          [77.718, 12.924],
          [77.702, 12.924],
          [77.702, 12.936],
        ],
      ],
    },
  },
  {
    id: 'CHG-BLR-03',
    kind: 'building' as const,
    classification: 'Transit Yard & Impervious Pad',
    confidence: 0.72,
    areaSqM: 9680,
    notes: 'Graded concrete apron and auxiliary sheds.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [77.674, 12.933],
          [77.686, 12.933],
          [77.686, 12.922],
          [77.674, 12.922],
          [77.674, 12.933],
        ],
      ],
    },
  },
  {
    id: 'CHG-BLR-04',
    kind: 'building' as const,
    classification: null,
    confidence: 0.44,
    areaSqM: 3120,
    notes: 'Low-confidence soil disturbance near perimeter boundary.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [77.721, 12.951],
          [77.731, 12.951],
          [77.731, 12.943],
          [77.721, 12.943],
          [77.721, 12.951],
        ],
      ],
    },
  },
]
const blrAssets = buildMockScenePairAssets('urban', BENGALURU_BBOX, BENGALURU_SHAPES)

const MUMBAI_PORT_BBOX: BoundingBox = [72.93, 18.92, 73.01, 18.98]
const MUMBAI_PORT_SHAPES = [
  {
    id: 'CHG-MUM-01',
    kind: 'port-pad' as const,
    classification: 'Logistics Warehouse Expansion',
    confidence: 0.92,
    areaSqM: 24600,
    notes: 'Twin high-bay logistics roofs added adjacent to container terminal.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [72.968, 18.962],
          [72.987, 18.962],
          [72.987, 18.949],
          [72.968, 18.949],
          [72.968, 18.962],
        ],
      ],
    },
  },
  {
    id: 'CHG-MUM-02',
    kind: 'port-pad' as const,
    classification: 'Container Stacking Hardstand',
    confidence: 0.81,
    areaSqM: 16800,
    notes: 'Paved staging area replacing scrubland.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [72.971, 18.941],
          [72.991, 18.941],
          [72.991, 18.929],
          [72.971, 18.929],
          [72.971, 18.941],
        ],
      ],
    },
  },
  {
    id: 'CHG-MUM-03',
    kind: 'port-pad' as const,
    classification: 'Access Road Widening',
    confidence: 0.58,
    areaSqM: 5400,
    notes: 'Linear asphalt corridor disturbance.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [72.944, 18.946],
          [72.957, 18.946],
          [72.957, 18.938],
          [72.944, 18.938],
          [72.944, 18.946],
        ],
      ],
    },
  },
]
const mumAssets = buildMockScenePairAssets('industrial', MUMBAI_PORT_BBOX, MUMBAI_PORT_SHAPES)

const RESERVOIR_BBOX: BoundingBox = [77.64, 12.95, 77.72, 13.01]
const RESERVOIR_SHAPES = [
  {
    id: 'CHG-WTR-01',
    kind: 'water-loss' as const,
    classification: 'Shoreline Recession / Exposed Bed',
    confidence: 0.91,
    areaSqM: 31200,
    notes: 'Seasonal drawdown exposing northern silt bank along reservoir margin.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [77.656, 12.987],
          [77.681, 12.987],
          [77.681, 12.973],
          [77.656, 12.973],
          [77.656, 12.987],
        ],
      ],
    },
  },
  {
    id: 'CHG-WTR-02',
    kind: 'water-loss' as const,
    classification: 'Wetland Encroachment / Siltation',
    confidence: 0.76,
    areaSqM: 12900,
    notes: 'Dry sediment accumulation along eastern inflow channel.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [77.688, 12.982],
          [77.707, 12.982],
          [77.707, 12.97],
          [77.688, 12.97],
          [77.688, 12.982],
        ],
      ],
    },
  },
  {
    id: 'CHG-WTR-03',
    kind: 'water-loss' as const,
    classification: 'Shallow Turbid Fringe',
    confidence: 0.48,
    areaSqM: 4850,
    notes: 'Borderline spectral shift along southern embankment.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [77.665, 12.968],
          [77.679, 12.968],
          [77.679, 12.96],
          [77.665, 12.96],
          [77.665, 12.968],
        ],
      ],
    },
  },
]
const wtrAssets = buildMockScenePairAssets('water', RESERVOIR_BBOX, RESERVOIR_SHAPES)

const FOREST_BBOX: BoundingBox = [76.52, 11.91, 76.6, 11.97]
const FOREST_SHAPES = [
  {
    id: 'CHG-FOR-01',
    kind: 'clearing' as const,
    classification: 'Canopy Clearing / Timber Harvest',
    confidence: 0.95,
    areaSqM: 42100,
    notes: 'Sharp NDVI drop corresponding to cleared rectangular parcel.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [76.554, 11.951],
          [76.578, 11.951],
          [76.578, 11.934],
          [76.554, 11.934],
          [76.554, 11.951],
        ],
      ],
    },
  },
  {
    id: 'CHG-FOR-02',
    kind: 'clearing' as const,
    classification: 'Haul Road Extension',
    confidence: 0.79,
    areaSqM: 8740,
    notes: 'Linear bare-earth cut connecting southern ridge.',
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [76.535, 11.93],
          [76.552, 11.93],
          [76.552, 11.92],
          [76.535, 11.92],
          [76.535, 11.93],
        ],
      ],
    },
  },
]
const forAssets = buildMockScenePairAssets('forest', FOREST_BBOX, FOREST_SHAPES)

// ---------------------------------------------------------------------------
// Exported Mock Scenes Catalog
// ---------------------------------------------------------------------------

export const MOCK_SCENES: SatelliteScene[] = [
  {
    id: 'S2A_BLR_20230214_T1',
    locationKey: 'blr-east',
    locationName: 'Bengaluru East Corridor',
    sensor: 'Sentinel-2A L2A',
    acquisitionDate: '2023-02-14',
    cloudCoverPct: 2.1,
    similarityScore: 0.94,
    bbox: BENGALURU_BBOX,
    rasterPath: 'data/mock/S2A_BLR_20230214_T1.tif',
    imageUrl: blrAssets.t1Url,
    thumbnailUrl: blrAssets.t1Url,
    crs: 'EPSG:32643',
    tags: ['urban expansion', 'built-up areas', 'commercial', 'bengaluru', 'peri-urban'],
    isMock: true,
  },
  {
    id: 'S2B_BLR_20250119_T2',
    locationKey: 'blr-east',
    locationName: 'Bengaluru East Corridor',
    sensor: 'Sentinel-2B L2A',
    acquisitionDate: '2025-01-19',
    cloudCoverPct: 3.4,
    similarityScore: 0.96,
    bbox: BENGALURU_BBOX,
    rasterPath: 'data/mock/S2B_BLR_20250119_T2.tif',
    imageUrl: blrAssets.t2Url,
    thumbnailUrl: blrAssets.t2Url,
    crs: 'EPSG:32643',
    tags: ['urban expansion', 'built-up areas', 'construction', 'bengaluru', 'impervious'],
    isMock: true,
  },
  {
    id: 'S2A_WTR_20230308_T1',
    locationKey: 'blr-lake',
    locationName: 'Varthur Basin & Lake Margin',
    sensor: 'Sentinel-2A L2A',
    acquisitionDate: '2023-03-08',
    cloudCoverPct: 1.8,
    similarityScore: 0.91,
    bbox: RESERVOIR_BBOX,
    rasterPath: 'data/mock/S2A_WTR_20230308_T1.tif',
    imageUrl: wtrAssets.t1Url,
    thumbnailUrl: wtrAssets.t1Url,
    crs: 'EPSG:32643',
    tags: ['water bodies', 'reservoir', 'shoreline', 'wetland', 'hydrology'],
    isMock: true,
  },
  {
    id: 'S2B_WTR_20241122_T2',
    locationKey: 'blr-lake',
    locationName: 'Varthur Basin & Lake Margin',
    sensor: 'Sentinel-2B L2A',
    acquisitionDate: '2024-11-22',
    cloudCoverPct: 5.6,
    similarityScore: 0.89,
    bbox: RESERVOIR_BBOX,
    rasterPath: 'data/mock/S2B_WTR_20241122_T2.tif',
    imageUrl: wtrAssets.t2Url,
    thumbnailUrl: wtrAssets.t2Url,
    crs: 'EPSG:32643',
    tags: ['water bodies', 'reservoir', 'shoreline recession', 'wetland', 'drought'],
    isMock: true,
  },
  {
    id: 'L9_MUM_20221112_T1',
    locationKey: 'mum-port',
    locationName: 'Navi Mumbai Logistics Zone',
    sensor: 'Landsat-9 OLI-2',
    acquisitionDate: '2022-11-12',
    cloudCoverPct: 4.5,
    similarityScore: 0.88,
    bbox: MUMBAI_PORT_BBOX,
    rasterPath: 'data/mock/L9_MUM_20221112_T1.tif',
    imageUrl: mumAssets.t1Url,
    thumbnailUrl: mumAssets.t1Url,
    crs: 'EPSG:32643',
    tags: ['built-up areas', 'industrial logistics', 'port', 'warehouses', 'urban expansion'],
    isMock: true,
  },
  {
    id: 'L9_MUM_20241203_T2',
    locationKey: 'mum-port',
    locationName: 'Navi Mumbai Logistics Zone',
    sensor: 'Landsat-9 OLI-2',
    acquisitionDate: '2024-12-03',
    cloudCoverPct: 2.9,
    similarityScore: 0.92,
    bbox: MUMBAI_PORT_BBOX,
    rasterPath: 'data/mock/L9_MUM_20241203_T2.tif',
    imageUrl: mumAssets.t2Url,
    thumbnailUrl: mumAssets.t2Url,
    crs: 'EPSG:32643',
    tags: ['built-up areas', 'industrial logistics', 'port', 'warehouses', 'urban expansion'],
    isMock: true,
  },
  {
    id: 'S2A_FOR_20230125_T1',
    locationKey: 'nilgiri-edge',
    locationName: 'Nilgiri Buffer Forest Block',
    sensor: 'Sentinel-2A L2A',
    acquisitionDate: '2023-01-25',
    cloudCoverPct: 6.2,
    similarityScore: 0.85,
    bbox: FOREST_BBOX,
    rasterPath: 'data/mock/S2A_FOR_20230125_T1.tif',
    imageUrl: forAssets.t1Url,
    thumbnailUrl: forAssets.t1Url,
    crs: 'EPSG:32643',
    tags: ['vegetation clearing', 'forest', 'canopy', 'deforestation', 'land cover'],
    isMock: true,
  },
  {
    id: 'S2B_FOR_20250204_T2',
    locationKey: 'nilgiri-edge',
    locationName: 'Nilgiri Buffer Forest Block',
    sensor: 'Sentinel-2B L2A',
    acquisitionDate: '2025-02-04',
    cloudCoverPct: 3.8,
    similarityScore: 0.87,
    bbox: FOREST_BBOX,
    rasterPath: 'data/mock/S2B_FOR_20250204_T2.tif',
    imageUrl: forAssets.t2Url,
    thumbnailUrl: forAssets.t2Url,
    crs: 'EPSG:32643',
    tags: ['vegetation clearing', 'forest', 'timber', 'deforestation', 'land cover'],
    isMock: true,
  },
]

// ---------------------------------------------------------------------------
// Pre-computed Mock Bi-Temporal Comparisons Indexed by locationKey
// ---------------------------------------------------------------------------

interface MockLocationComparisonSeed {
  bbox: BoundingBox
  assets: ReturnType<typeof buildMockScenePairAssets>
  registrationErrorPx: number
  shapes: Array<{
    id: string
    classification: string | null
    confidence: number
    areaSqM: number
    notes: string
    geometry: ChangeFeature['geometry']
  }>
}

const LOCATION_COMPARISONS: Record<string, MockLocationComparisonSeed> = {
  'blr-east': {
    bbox: BENGALURU_BBOX,
    assets: blrAssets,
    registrationErrorPx: 0.34,
    shapes: BENGALURU_SHAPES,
  },
  'blr-lake': {
    bbox: RESERVOIR_BBOX,
    assets: wtrAssets,
    registrationErrorPx: 0.41,
    shapes: RESERVOIR_SHAPES,
  },
  'mum-port': {
    bbox: MUMBAI_PORT_BBOX,
    assets: mumAssets,
    registrationErrorPx: 0.29,
    shapes: MUMBAI_PORT_SHAPES,
  },
  'nilgiri-edge': {
    bbox: FOREST_BBOX,
    assets: forAssets,
    registrationErrorPx: 0.52,
    shapes: FOREST_SHAPES,
  },
}

export function buildMockComparison(
  t1Scene: SatelliteScene,
  t2Scene: SatelliteScene,
  threshold: number,
): ComparisonAnalysis {
  const sameLocation = t1Scene.locationKey === t2Scene.locationKey
  const seed = sameLocation ? LOCATION_COMPARISONS[t1Scene.locationKey] : undefined

  if (!seed) {
    return {
      id: `mock-cmp-${t1Scene.id}-${t2Scene.id}`,
      t1SceneId: t1Scene.id,
      t2SceneId: t2Scene.id,
      t1Date: t1Scene.acquisitionDate,
      t2Date: t2Scene.acquisitionDate,
      t1ImageUrl: t1Scene.imageUrl,
      t2ImageUrl: t2Scene.imageUrl,
      maskOverlayUrl: null,
      bounds: t2Scene.bbox ?? t1Scene.bbox,
      changedAreaSqM: null,
      registrationErrorPx: null,
      confidenceScore: null,
      crsMatch: false,
      thresholdUsed: threshold,
      geojson: null,
      geojsonWarning:
        'Selected Before (T1) and After (T2) scenes cover non-overlapping footprints. Select two dates from the same area to compute change polygons.',
      isMock: true,
    }
  }

  const features: ChangeFeature[] = seed.shapes.map((s) => {
    const previews = seed.assets.regionPreviews[s.id]
    return {
      type: 'Feature',
      id: s.id,
      geometry: s.geometry,
      properties: {
        regionId: s.id,
        classification: s.classification,
        confidence: s.confidence,
        areaSqM: s.areaSqM,
        beforePreviewUrl: previews?.beforeUrl ?? null,
        afterPreviewUrl: previews?.afterUrl ?? null,
        maskPreviewUrl: previews?.maskUrl ?? null,
        notes: s.notes,
      },
    }
  })

  const passing = features.filter((f) => (f.properties.confidence ?? 0) >= threshold)
  const totalChangedArea = passing.reduce((acc, f) => acc + (f.properties.areaSqM ?? 0), 0)
  const meanConfidence =
    passing.length > 0
      ? Number(
          (
            passing.reduce((acc, f) => acc + (f.properties.confidence ?? 0), 0) / passing.length
          ).toFixed(2),
        )
      : null

  return {
    id: `mock-cmp-${t1Scene.id}-${t2Scene.id}`,
    t1SceneId: t1Scene.id,
    t2SceneId: t2Scene.id,
    t1Date: t1Scene.acquisitionDate,
    t2Date: t2Scene.acquisitionDate,
    t1ImageUrl: t1Scene.imageUrl,
    t2ImageUrl: t2Scene.imageUrl,
    maskOverlayUrl: seed.assets.maskUrl,
    bounds: seed.bbox,
    changedAreaSqM: passing.length > 0 ? totalChangedArea : 0,
    registrationErrorPx: seed.registrationErrorPx,
    confidenceScore: meanConfidence,
    crsMatch: t1Scene.crs !== null && t1Scene.crs === t2Scene.crs,
    thresholdUsed: threshold,
    geojson: {
      type: 'FeatureCollection',
      features,
    },
    geojsonWarning: null,
    isMock: true,
  }
}
