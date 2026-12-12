import { useEffect, useMemo, useState } from 'react'
import {
  GeoJSON,
  ImageOverlay,
  MapContainer,
  Rectangle,
  TileLayer,
  Tooltip,
  useMap,
  useMapEvents,
} from 'react-leaflet'
import type { Layer, PathOptions } from 'leaflet'
import {
  AlertTriangle,
  Crosshair,
  Eye,
  EyeOff,
  Globe,
  Layers,
  Maximize2,
} from 'lucide-react'
import type {
  BasemapMode,
  BoundingBox,
  ChangeFeature,
  ChangeFeatureCollection,
  ComparisonAnalysis,
  LeafletBoundsTuple,
  SatelliteScene,
} from '../types'
import {
  bboxToLeafletBounds,
  buildSquareBboxFromSpan,
  DEFAULT_MAP_ZOOM,
  estimateTilePixels,
  formatBboxShort,
  getGeometryBounds,
  getRecommendedZoomForSpan,
  MAX_TILE_SPAN_KM,
  MIN_TILE_SPAN_KM,
  RECOMMENDED_TILE_SPAN_KM,
  TILE_SPAN_PRESETS_KM,
} from '../utils/geo'

export type AnalyzedImageLayerMode = 'none' | 'before' | 'after'

interface MapViewportProps {
  scenes: SatelliteScene[]
  selectedScene: SatelliteScene | null
  t1Scene: SatelliteScene | null
  t2Scene: SatelliteScene | null
  comparison: ComparisonAnalysis | null
  selectedRegionId: string | null
  confidenceThreshold: number
  showGeoJsonOverlay: boolean
  geoJsonOpacity: number
  aoiEnabled: boolean
  aoiBbox: BoundingBox
  tileSpanKm: number
  fitRequestToken: number
  focusBoundsOverride: LeafletBoundsTuple | null
  onToggleGeoJsonOverlay: (show: boolean) => void
  onGeoJsonOpacityChange: (opacity: number) => void
  onTileSpanChange: (spanKm: number) => void
  onSelectScene: (scene: SatelliteScene) => void
  onSelectRegion: (regionId: string) => void
  onMapBoundsChange: (bbox: BoundingBox) => void
  onRequestFitBounds: () => void
  onPickMapTile: (bbox: BoundingBox) => void
}

function getCategoryColor(feature?: ChangeFeature): string {
  switch (feature?.properties.category) {
    case 'infrastructure':
      return '#ef4444'
    case 'vegetation_loss':
      return '#f59e0b'
    case 'vegetation_gain':
      return '#10b981'
    default:
      return '#38bdf8'
  }
}

function MapBoundsSynchronizer({
  targetBounds,
  fitRequestToken,
  zoomRequestToken,
  targetZoom,
  pickTileMode,
  tileSpanKm,
  onMapBoundsChange,
  onMapZoomChange,
  onPickHoverChange,
  onPickMapTile,
}: {
  targetBounds: LeafletBoundsTuple | null
  fitRequestToken: number
  zoomRequestToken: number
  targetZoom: number
  pickTileMode: boolean
  tileSpanKm: number
  onMapBoundsChange: (bbox: BoundingBox) => void
  onMapZoomChange: (zoom: number) => void
  onPickHoverChange: (bbox: BoundingBox | null) => void
  onPickMapTile: (bbox: BoundingBox) => void
}) {
  const map = useMap()

  useMapEvents({
    moveend() {
      const b = map.getBounds()
      onMapBoundsChange([
        Number(b.getWest().toFixed(4)),
        Number(b.getSouth().toFixed(4)),
        Number(b.getEast().toFixed(4)),
        Number(b.getNorth().toFixed(4)),
      ])
      onMapZoomChange(map.getZoom())
    },
    zoomend() {
      onMapZoomChange(map.getZoom())
    },
    mousemove(e) {
      if (!pickTileMode) return
      onPickHoverChange(buildSquareBboxFromSpan(e.latlng.lat, e.latlng.lng, tileSpanKm))
    },
    mouseout() {
      if (!pickTileMode) return
      onPickHoverChange(null)
    },
    click(e) {
      if (!pickTileMode) return
      onPickHoverChange(null)
      onPickMapTile(buildSquareBboxFromSpan(e.latlng.lat, e.latlng.lng, tileSpanKm))
    },
  })

  useEffect(() => {
    onMapZoomChange(map.getZoom())
    const container = map.getContainer()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => {
      map.invalidateSize({ animate: false })
    })
    observer.observe(container)
    return () => observer.disconnect()
  }, [map, onMapZoomChange])

  useEffect(() => {
    if (!targetBounds) return
    map.fitBounds(targetBounds, {
      padding: [40, 40],
      maxZoom: 15,
      animate: true,
    })
  }, [map, targetBounds, fitRequestToken])

  useEffect(() => {
    if (zoomRequestToken === 0) return
    map.setZoom(targetZoom, { animate: true })
  }, [map, targetZoom, zoomRequestToken])

  return null
}

const SATELLITE_BASEMAP_URL =
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
const SATELLITE_ATTRIBUTION =
  'Basemap: Esri World Imagery (Esri, Maxar, Earthstar Geographics)'

const DARK_BASEMAP_URL =
  'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png'
const DARK_ATTRIBUTION =
  'Basemap: © OpenStreetMap contributors, © CARTO'

export function MapViewport({
  scenes,
  selectedScene,
  t1Scene,
  t2Scene,
  comparison,
  selectedRegionId,
  confidenceThreshold,
  showGeoJsonOverlay,
  geoJsonOpacity,
  aoiEnabled,
  aoiBbox,
  tileSpanKm,
  fitRequestToken,
  focusBoundsOverride,
  onToggleGeoJsonOverlay,
  onGeoJsonOpacityChange,
  onTileSpanChange,
  onSelectScene,
  onSelectRegion,
  onMapBoundsChange,
  onRequestFitBounds,
  onPickMapTile,
}: MapViewportProps) {
  const [basemapMode, setBasemapMode] = useState<BasemapMode>('satellite')
  const [analyzedLayer, setAnalyzedLayer] = useState<AnalyzedImageLayerMode>('after')
  const [sceneOverlayOpacity, setSceneOverlayOpacity] = useState<number>(0.9)
  const [pickTileMode, setPickTileMode] = useState<boolean>(false)
  const [hoverPickBbox, setHoverPickBbox] = useState<BoundingBox | null>(null)
  const [mapZoom, setMapZoom] = useState<number>(DEFAULT_MAP_ZOOM)
  const [zoomRequestToken, setZoomRequestToken] = useState<number>(0)

  const tilePx = estimateTilePixels(tileSpanKm)
  const recZoom = getRecommendedZoomForSpan(tileSpanKm)
  const isOptimalZoom = mapZoom >= recZoom.min && mapZoom <= recZoom.max
  const isRecommendedSpan = Math.abs(tileSpanKm - RECOMMENDED_TILE_SPAN_KM) < 0.05

  useEffect(() => {
    if (!pickTileMode) {
      setHoverPickBbox(null)
      return
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPickTileMode(false)
        setHoverPickBbox(null)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [pickTileMode])

  const activeImageBounds = useMemo<LeafletBoundsTuple | null>(() => {
    const bbox = comparison?.bounds ?? selectedScene?.bbox ?? t2Scene?.bbox ?? t1Scene?.bbox ?? null
    return bbox ? bboxToLeafletBounds(bbox) : null
  }, [comparison, selectedScene, t1Scene, t2Scene])

  const selectedRegionBounds = useMemo<LeafletBoundsTuple | null>(() => {
    if (!selectedRegionId || !comparison?.geojson) return null
    const found = comparison.geojson.features.find((f) => f.properties.regionId === selectedRegionId)
    return found ? getGeometryBounds(found.geometry) : null
  }, [comparison, selectedRegionId])

  const fitBoundsTarget = focusBoundsOverride ?? selectedRegionBounds ?? activeImageBounds

  const activeImageUrl = useMemo<string | null>(() => {
    if (analyzedLayer === 'none') return null
    if (analyzedLayer === 'before') {
      return comparison?.t1ImageUrl ?? t1Scene?.imageUrl ?? selectedScene?.imageUrl ?? null
    }
    return comparison?.t2ImageUrl ?? t2Scene?.imageUrl ?? selectedScene?.imageUrl ?? null
  }, [analyzedLayer, comparison, t1Scene, t2Scene, selectedScene])

  const filteredGeoJson = useMemo<ChangeFeatureCollection | null>(() => {
    if (!comparison?.geojson) return null
    const passing = comparison.geojson.features.filter((feature) => {
      const conf = feature.properties.confidence
      return conf === null || conf >= confidenceThreshold
    })
    return {
      type: 'FeatureCollection',
      features: passing,
    }
  }, [comparison, confidenceThreshold])

  const visibleFeatureCount = filteredGeoJson?.features.length ?? 0

  const uniqueFootprints = useMemo(() => {
    const groups = new Map<
      string,
      { locationKey: string; representative: SatelliteScene; bbox: BoundingBox; count: number; hasT1: boolean; hasT2: boolean; isSelected: boolean }
    >()
    for (const scene of scenes) {
      if (!scene.bbox) continue
      const key = `${scene.locationKey}::${scene.bbox.join(',')}`
      const isT1 = t1Scene?.id === scene.id
      const isT2 = t2Scene?.id === scene.id
      const isSelected = selectedScene?.id === scene.id
      const existing = groups.get(key)
      if (!existing) {
        groups.set(key, {
          locationKey: scene.locationKey,
          representative: scene,
          bbox: scene.bbox,
          count: 1,
          hasT1: isT1,
          hasT2: isT2,
          isSelected,
        })
      } else {
        existing.count += 1
        existing.hasT1 = existing.hasT1 || isT1
        existing.hasT2 = existing.hasT2 || isT2
        existing.isSelected = existing.isSelected || isSelected
        if (isSelected || isT2 || isT1) {
          existing.representative = scene
        }
      }
    }
    return Array.from(groups.values())
  }, [scenes, selectedScene, t1Scene, t2Scene])

  const styleFeature = (feature?: ChangeFeature): PathOptions => {
    const isSelected = feature?.properties.regionId === selectedRegionId
    const baseFillOpacity = Math.max(0.12, geoJsonOpacity * 0.44)
    const color = getCategoryColor(feature)

    if (isSelected) {
      return {
        color: '#ffffff',
        weight: 3,
        opacity: 1,
        fillColor: color,
        fillOpacity: Math.min(0.75, baseFillOpacity + 0.22),
      }
    }

    return {
      color,
      weight: 1.75,
      opacity: geoJsonOpacity,
      fillColor: color,
      fillOpacity: baseFillOpacity,
    }
  }

  const handleEachFeature = (feature: ChangeFeature, layer: Layer) => {
    if (pickTileMode) return
    const { regionId, classification, confidence } = feature.properties
    const confLabel = confidence !== null ? `Confidence: ${Math.round(confidence * 100)}%` : 'Confidence N/A'
    layer.bindTooltip(
      `<div style="font-size: 12px; line-height: 1.4;">
        <strong>${regionId}</strong><br/>
        <span>${classification ?? 'Detected Change'}</span><br/>
        <span style="color: #94a3b8;">${confLabel}</span>
      </div>`,
      { sticky: true, direction: 'top' },
    )
    layer.on({
      click: () => {
        if (!pickTileMode) onSelectRegion(regionId)
      },
    })
  }

  const geoJsonLayerKey = `${comparison?.id ?? 'none'}-${confidenceThreshold.toFixed(2)}-${selectedRegionId ?? 'none'}-${geoJsonOpacity.toFixed(2)}-${pickTileMode ? 'pick' : 'view'}`

  return (
    <div className="relative flex h-full w-full flex-col overflow-hidden bg-slate-950">
      {/* Compact Grouped Map Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-slate-900/75 px-3 py-1.5 text-xs">
        {/* Imagery Group */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5" title="Switch background map style">
            <Globe className="h-3.5 w-3.5 text-slate-400" />
            <div className="flex overflow-hidden rounded-md bg-slate-950 p-0.5 ring-1 ring-slate-800">
              <button
                type="button"
                onClick={() => setBasemapMode('satellite')}
                className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  basemapMode === 'satellite'
                    ? 'bg-slate-800 text-slate-100'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Satellite
              </button>
              <button
                type="button"
                onClick={() => setBasemapMode('dark')}
                className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  basemapMode === 'dark'
                    ? 'bg-slate-800 text-slate-100'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Dark Map
              </button>
            </div>
          </div>

          <div
            className="flex items-center gap-2"
            title="Show the selected Before or After satellite scene on top of the basemap"
          >
            <Layers className="h-3.5 w-3.5 text-cyan-400" />
            <span className="text-[11px] font-medium text-slate-400">Imagery:</span>
            <div className="flex overflow-hidden rounded-md bg-slate-950 p-0.5 ring-1 ring-slate-800">
              {(['none', 'before', 'after'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setAnalyzedLayer(mode)}
                  className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
                    analyzedLayer === mode
                      ? mode === 'before'
                        ? 'bg-amber-500/20 text-amber-300'
                        : mode === 'after'
                          ? 'bg-cyan-500/20 text-cyan-300'
                          : 'bg-slate-800 text-slate-100'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {mode === 'before' ? 'Before' : mode === 'after' ? 'After' : 'Off'}
                </button>
              ))}
            </div>
            {analyzedLayer !== 'none' && (
              <input
                type="range"
                min={0.2}
                max={1}
                step={0.05}
                value={sceneOverlayOpacity}
                onChange={(e) => setSceneOverlayOpacity(Number(e.target.value))}
                aria-label="Scene image opacity"
                title={`Scene image opacity: ${Math.round(sceneOverlayOpacity * 100)}%`}
                className="w-16 accent-cyan-400"
              />
            )}
          </div>
        </div>

        {/* Changes Overlay & View Controls */}
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => onToggleGeoJsonOverlay(!showGeoJsonOverlay)}
            title="Show or hide detected change regions on the map"
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
              showGeoJsonOverlay
                ? 'bg-cyan-500/15 text-cyan-300 ring-1 ring-cyan-500/40'
                : 'bg-slate-950 text-slate-400 ring-1 ring-slate-800 hover:text-slate-200'
            }`}
          >
            {showGeoJsonOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            <span>Changes</span>
            {visibleFeatureCount > 0 && (
              <span className="rounded-full bg-slate-900/80 px-1.5 py-0.2 text-[10px] font-semibold">
                {visibleFeatureCount}
              </span>
            )}
          </button>

          <label
            className="flex items-center gap-2 text-[11px] text-slate-400"
            title="Adjust transparency of change polygons"
          >
            <span>Opacity</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={geoJsonOpacity}
              disabled={!showGeoJsonOverlay}
              onChange={(e) => onGeoJsonOpacityChange(Number(e.target.value))}
              aria-label="Change overlay opacity"
              className="w-20 accent-cyan-400 disabled:opacity-35"
            />
            <span className="w-8 font-mono text-[11px] text-slate-300">
              {Math.round(geoJsonOpacity * 100)}%
            </span>
          </label>

          <button
            type="button"
            onClick={() => setPickTileMode((prev) => !prev)}
            title={`Click anywhere on the world map to fetch a ${tileSpanKm.toFixed(1)} km × ${tileSpanKm.toFixed(1)} km (${tilePx}×${tilePx} px) Sentinel-2 tile`}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
              pickTileMode
                ? 'bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/70'
                : 'bg-slate-800/90 text-slate-200 hover:bg-slate-700 hover:text-cyan-300'
            }`}
          >
            <Crosshair className="h-3.5 w-3.5" />
            {pickTileMode ? 'Click Map…' : 'Pick Tile'}
          </button>

          <button
            type="button"
            disabled={!activeImageBounds}
            onClick={onRequestFitBounds}
            title="Center and zoom map to the active scene bounds"
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-800/90 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition-colors hover:bg-slate-700 hover:text-cyan-300 disabled:opacity-40"
          >
            <Maximize2 className="h-3.5 w-3.5" />
            Center
          </button>
        </div>
      </div>

      {/* Warning banner for invalid/missing GeoJSON */}
      {comparison?.geojsonWarning && (
        <div className="flex items-center gap-2 border-b border-amber-500/25 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>{comparison.geojsonWarning}</span>
        </div>
      )}

      {/* Leaflet Canvas */}
      <div className={`relative min-h-0 flex-1 ${pickTileMode ? 'cursor-crosshair' : ''}`}>
        {pickTileMode && (
          <div
            onClick={(e) => e.stopPropagation()}
            className="absolute top-3 left-1/2 z-[450] flex max-w-[92%] -translate-x-1/2 flex-wrap items-center justify-center gap-2.5 rounded-xl bg-slate-950/92 px-3.5 py-2 text-xs text-slate-200 ring-1 ring-cyan-400/60 shadow-lg backdrop-blur-xs"
          >
            <span className="font-medium text-cyan-200">
              Click map: {tileSpanKm.toFixed(1)} × {tileSpanKm.toFixed(1)} km ({tilePx}px)
              {isRecommendedSpan ? ' • Rec.' : ''}
            </span>
            <div className="flex items-center gap-1.5">
              <input
                type="range"
                min={MIN_TILE_SPAN_KM}
                max={MAX_TILE_SPAN_KM}
                step={0.5}
                value={tileSpanKm}
                onChange={(e) => onTileSpanChange(Number(e.target.value))}
                aria-label="Pick tile range in kilometers"
                className="w-20 accent-cyan-400"
              />
              {TILE_SPAN_PRESETS_KM.map((presetKm) => {
                const active = Math.abs(tileSpanKm - presetKm) < 0.05
                return (
                  <button
                    key={presetKm}
                    type="button"
                    onClick={() => onTileSpanChange(presetKm)}
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors ${
                      active
                        ? 'bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/60'
                        : 'bg-slate-900 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {presetKm}km{presetKm === RECOMMENDED_TILE_SPAN_KM ? ' ★' : ''}
                  </button>
                )
              })}
            </div>
            <span className="text-[11px] text-slate-400">Esc to cancel</span>
          </div>
        )}
        <MapContainer
          center={[12.94, 77.7]}
          zoom={DEFAULT_MAP_ZOOM}
          className={`h-full w-full bg-slate-950 ${pickTileMode ? 'cursor-crosshair' : ''}`}
          zoomControl={true}
        >
          <MapBoundsSynchronizer
            targetBounds={fitBoundsTarget}
            fitRequestToken={fitRequestToken}
            zoomRequestToken={zoomRequestToken}
            targetZoom={recZoom.target}
            pickTileMode={pickTileMode}
            tileSpanKm={tileSpanKm}
            onMapBoundsChange={onMapBoundsChange}
            onMapZoomChange={setMapZoom}
            onPickHoverChange={setHoverPickBbox}
            onPickMapTile={(bbox) => {
              setPickTileMode(false)
              setHoverPickBbox(null)
              onPickMapTile(bbox)
            }}
          />

          {/* Background Basemap */}
          <TileLayer
            key={basemapMode}
            url={basemapMode === 'satellite' ? SATELLITE_BASEMAP_URL : DARK_BASEMAP_URL}
            attribution={basemapMode === 'satellite' ? SATELLITE_ATTRIBUTION : DARK_ATTRIBUTION}
            maxZoom={19}
          />

          {/* Live 2.5km Tile Hover Preview during Pick Tile mode */}
          {pickTileMode && hoverPickBbox && (
            <Rectangle
              bounds={bboxToLeafletBounds(hoverPickBbox)}
              interactive={false}
              pathOptions={{
                color: '#22d3ee',
                weight: 2,
                dashArray: '5 4',
                fillColor: '#22d3ee',
                fillOpacity: 0.14,
              }}
            />
          )}

          {/* Area of Interest Filter Box */}
          {aoiEnabled && (
            <Rectangle
              bounds={bboxToLeafletBounds(aoiBbox)}
              interactive={false}
              pathOptions={{
                color: '#38bdf8',
                weight: 1.5,
                dashArray: '6 4',
                fill: false,
                opacity: 0.8,
              }}
            />
          )}

          {/* Deduplicated Search Result Footprints (non-interactive while picking) */}
          {uniqueFootprints.map((fp) => {
            const active = fp.isSelected || fp.hasT1 || fp.hasT2
            return (
              <Rectangle
                key={`${fp.locationKey}-${fp.bbox.join(',')}-${pickTileMode ? 'pick' : 'view'}`}
                bounds={bboxToLeafletBounds(fp.bbox)}
                interactive={!pickTileMode}
                pathOptions={{
                  color: fp.hasT1 ? '#f59e0b' : fp.hasT2 ? '#22d3ee' : active ? '#e2e8f0' : '#64748b',
                  weight: active ? 2 : 1,
                  dashArray: fp.hasT1 || fp.hasT2 ? undefined : '4 4',
                  fillOpacity: 0.04,
                }}
                eventHandlers={
                  pickTileMode
                    ? undefined
                    : {
                        click: () => onSelectScene(fp.representative),
                      }
                }
              >
                {!pickTileMode && (
                  <Tooltip sticky>
                    <div className="text-xs">
                      <div className="font-semibold">{fp.representative.locationName || fp.representative.id}</div>
                      <div className="text-slate-400">
                        {fp.count} scene{fp.count === 1 ? '' : 's'} • {formatBboxShort(fp.bbox)}
                      </div>
                    </div>
                  </Tooltip>
                )}
              </Rectangle>
            )
          })}

          {/* Analyzed Satellite Scene ImageOverlay (Before or After) */}
          {activeImageUrl && activeImageBounds && (
            <ImageOverlay
              key={`${analyzedLayer}-${activeImageUrl.slice(0, 64)}`}
              url={activeImageUrl}
              bounds={activeImageBounds}
              opacity={sceneOverlayOpacity}
            />
          )}

          {/* Detected Change Polygons */}
          {showGeoJsonOverlay && filteredGeoJson && (
            <GeoJSON
              key={geoJsonLayerKey}
              data={filteredGeoJson}
              interactive={!pickTileMode}
              style={(feature) => styleFeature(feature as unknown as ChangeFeature)}
              onEachFeature={(feature, layer) =>
                handleEachFeature(feature as unknown as ChangeFeature, layer)
              }
            />
          )}
        </MapContainer>

        {/* Clean Bottom-Left Category Legend Pill */}
        <div className="pointer-events-none absolute bottom-2.5 left-2.5 z-[400] flex max-w-[calc(100%-12rem)] flex-wrap items-center gap-x-3 gap-y-1 rounded-lg bg-slate-950/88 px-2.5 py-1.5 text-[11px] text-slate-300 ring-1 ring-slate-800/90 backdrop-blur-xs">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs bg-rose-500" />
            Infra
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs bg-amber-500" />
            Veg Loss
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs bg-emerald-500" />
            Veg Gain
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs bg-sky-400" />
            Surface
          </span>
        </div>

        {/* Top-Right Zoom & Optimal Scale Guidance Pill (avoids attribution collision) */}
        <div className="absolute top-2.5 right-2.5 z-[400] flex items-center gap-2 rounded-lg bg-slate-950/88 px-2.5 py-1 text-[11px] text-slate-300 ring-1 ring-slate-800/90 backdrop-blur-xs">
          <span className="font-mono text-slate-200">Z{mapZoom}</span>
          {isOptimalZoom ? (
            <span
              className="text-emerald-300"
              title={`Zoom ${recZoom.min}–${recZoom.max} is optimal for ${tileSpanKm.toFixed(1)} km Sentinel-2 tiles at 10 m/px`}
            >
              • Optimal ({recZoom.min}–{recZoom.max})
            </span>
          ) : (
            <button
              type="button"
              onClick={() => setZoomRequestToken((n) => n + 1)}
              title={`Jump to recommended zoom ${recZoom.target} for ${tileSpanKm.toFixed(1)} km tiles`}
              className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-medium text-cyan-300 ring-1 ring-cyan-500/40 transition-colors hover:bg-cyan-500/30"
            >
              Zoom {recZoom.target}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
