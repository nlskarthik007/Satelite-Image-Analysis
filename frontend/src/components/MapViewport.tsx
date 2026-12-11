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
import { bboxToLeafletBounds, formatBboxShort, getGeometryBounds } from '../utils/geo'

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
  fitRequestToken: number
  focusBoundsOverride: LeafletBoundsTuple | null
  onToggleGeoJsonOverlay: (show: boolean) => void
  onGeoJsonOpacityChange: (opacity: number) => void
  onSelectScene: (scene: SatelliteScene) => void
  onSelectRegion: (regionId: string) => void
  onMapBoundsChange: (bbox: BoundingBox) => void
  onRequestFitBounds: () => void
}

function MapBoundsSynchronizer({
  targetBounds,
  fitRequestToken,
  onMapBoundsChange,
}: {
  targetBounds: LeafletBoundsTuple | null
  fitRequestToken: number
  onMapBoundsChange: (bbox: BoundingBox) => void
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
    },
  })

  useEffect(() => {
    if (!targetBounds) return
    map.fitBounds(targetBounds, {
      padding: [36, 36],
      maxZoom: 15,
      animate: true,
    })
  }, [map, targetBounds, fitRequestToken])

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
  fitRequestToken,
  focusBoundsOverride,
  onToggleGeoJsonOverlay,
  onGeoJsonOpacityChange,
  onSelectScene,
  onSelectRegion,
  onMapBoundsChange,
  onRequestFitBounds,
}: MapViewportProps) {
  const [basemapMode, setBasemapMode] = useState<BasemapMode>('satellite')
  const [analyzedLayer, setAnalyzedLayer] = useState<AnalyzedImageLayerMode>('after')
  const [sceneOverlayOpacity, setSceneOverlayOpacity] = useState<number>(0.88)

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

  const totalFeatureCount = comparison?.geojson?.features.length ?? 0
  const visibleFeatureCount = filteredGeoJson?.features.length ?? 0

  const styleFeature = (feature?: ChangeFeature): PathOptions => {
    const isSelected = feature?.properties.regionId === selectedRegionId
    const conf = feature?.properties.confidence ?? 0.5
    const baseFillOpacity = Math.max(0.08, geoJsonOpacity * 0.45)

    if (isSelected) {
      return {
        color: '#f59e0b',
        weight: 3,
        opacity: Math.min(1, geoJsonOpacity + 0.15),
        fillColor: '#f59e0b',
        fillOpacity: Math.min(0.75, baseFillOpacity + 0.18),
      }
    }

    const color = conf >= 0.85 ? '#22d3ee' : conf >= 0.65 ? '#38bdf8' : '#94a3b8'
    return {
      color,
      weight: 1.75,
      opacity: geoJsonOpacity,
      fillColor: color,
      fillOpacity: baseFillOpacity,
    }
  }

  const handleEachFeature = (feature: ChangeFeature, layer: Layer) => {
    const { regionId, classification, confidence } = feature.properties
    const confLabel = confidence !== null ? `${Math.round(confidence * 100)}%` : 'N/A'
    layer.bindTooltip(
      `<div style="font-family: ui-monospace, monospace; font-size: 11px;">
        <strong>${regionId}</strong><br/>
        ${classification ?? 'Unclassified'} (${confLabel})
      </div>`,
      { sticky: true, direction: 'top' },
    )
    layer.on({
      click: () => {
        onSelectRegion(regionId)
      },
    })
  }

  const geoJsonLayerKey = `${comparison?.id ?? 'none'}-${confidenceThreshold.toFixed(2)}-${selectedRegionId ?? 'none'}-${geoJsonOpacity.toFixed(2)}`

  return (
    <div className="relative flex h-full w-full flex-col bg-slate-950">
      {/* Top Map Layer Controls HUD */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-900/90 px-3 py-2 text-xs">
        {/* Left: Basemap vs Analyzed Imagery Separation */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5">
            <Globe className="h-3.5 w-3.5 text-slate-400" />
            <span className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
              Basemap
            </span>
            <div className="flex overflow-hidden rounded border border-slate-700 bg-slate-950">
              <button
                type="button"
                onClick={() => setBasemapMode('satellite')}
                className={`px-2 py-0.5 text-[11px] transition-colors ${
                  basemapMode === 'satellite'
                    ? 'bg-slate-700 text-slate-100'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Satellite
              </button>
              <button
                type="button"
                onClick={() => setBasemapMode('dark')}
                className={`px-2 py-0.5 text-[11px] transition-colors ${
                  basemapMode === 'dark'
                    ? 'bg-slate-700 text-slate-100'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Dark Ref
              </button>
            </div>
          </div>

          <div className="h-4 w-px bg-slate-800" />

          <div className="flex items-center gap-1.5">
            <Layers className="h-3.5 w-3.5 text-cyan-400" />
            <span className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
              Scene Layer
            </span>
            <div className="flex overflow-hidden rounded border border-slate-700 bg-slate-950">
              {(['none', 'before', 'after'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setAnalyzedLayer(mode)}
                  className={`px-2 py-0.5 text-[11px] capitalize transition-colors ${
                    analyzedLayer === mode
                      ? mode === 'before'
                        ? 'bg-amber-500/25 text-amber-300'
                        : mode === 'after'
                          ? 'bg-cyan-500/25 text-cyan-300'
                          : 'bg-slate-700 text-slate-100'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {mode === 'before' ? 'Before (T1)' : mode === 'after' ? 'After (T2)' : 'Off'}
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
                aria-label="Analyzed scene overlay opacity"
                title={`Scene overlay opacity: ${Math.round(sceneOverlayOpacity * 100)}%`}
                className="w-14 accent-cyan-400"
              />
            )}
          </div>
        </div>

        {/* Right: GeoJSON Change Overlay Controls & Fit Bounds */}
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => onToggleGeoJsonOverlay(!showGeoJsonOverlay)}
            className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
              showGeoJsonOverlay
                ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                : 'border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200'
            }`}
          >
            {showGeoJsonOverlay ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
            Change Polygons
            {totalFeatureCount > 0 && (
              <span className="font-mono text-[10px] opacity-80">
                ({visibleFeatureCount}/{totalFeatureCount})
              </span>
            )}
          </button>

          <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
            <span className="text-[10px] text-slate-400 uppercase">Opacity</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={geoJsonOpacity}
              disabled={!showGeoJsonOverlay}
              onChange={(e) => onGeoJsonOpacityChange(Number(e.target.value))}
              aria-label="Change overlay opacity"
              className="w-20 accent-cyan-400 disabled:opacity-40"
            />
            <span className="w-8 font-mono text-[10px] text-slate-300">
              {Math.round(geoJsonOpacity * 100)}%
            </span>
          </label>

          <button
            type="button"
            disabled={!activeImageBounds}
            onClick={onRequestFitBounds}
            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[11px] text-slate-300 transition-colors hover:border-cyan-500/50 hover:text-cyan-300 disabled:opacity-40"
            title="Fit map to active scene bounds"
          >
            <Maximize2 className="h-3 w-3" />
            Fit Bounds
          </button>
        </div>
      </div>

      {/* Warning banner for invalid/missing GeoJSON or missing scene image */}
      {comparison?.geojsonWarning && (
        <div className="flex items-center gap-2 border-b border-amber-500/30 bg-amber-500/10 px-3 py-1.5 text-[11px] text-amber-200">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span>{comparison.geojsonWarning}</span>
        </div>
      )}

      {/* Leaflet Canvas */}
      <div className="relative min-h-0 flex-1">
        <MapContainer
          center={[12.94, 77.7]}
          zoom={12}
          className="h-full w-full bg-slate-950"
          zoomControl={true}
        >
          <MapBoundsSynchronizer
            targetBounds={fitBoundsTarget}
            fitRequestToken={fitRequestToken}
            onMapBoundsChange={onMapBoundsChange}
          />

          {/* Basemap Tile Layer (Conceptually separate from analyzed imagery) */}
          <TileLayer
            key={basemapMode}
            url={basemapMode === 'satellite' ? SATELLITE_BASEMAP_URL : DARK_BASEMAP_URL}
            attribution={basemapMode === 'satellite' ? SATELLITE_ATTRIBUTION : DARK_ATTRIBUTION}
            maxZoom={19}
          />

          {/* AOI Bounding Box Filter Indicator */}
          {aoiEnabled && (
            <Rectangle
              bounds={bboxToLeafletBounds(aoiBbox)}
              pathOptions={{
                color: '#38bdf8',
                weight: 1.5,
                dashArray: '6 4',
                fill: false,
                opacity: 0.75,
              }}
            >
              <Tooltip sticky>Active AOI Search Filter</Tooltip>
            </Rectangle>
          )}

          {/* Search Result Footprints */}
          {scenes.map((scene) => {
            if (!scene.bbox) return null
            const isSelected = selectedScene?.id === scene.id
            const isT1 = t1Scene?.id === scene.id
            const isT2 = t2Scene?.id === scene.id

            return (
              <Rectangle
                key={scene.id}
                bounds={bboxToLeafletBounds(scene.bbox)}
                pathOptions={{
                  color: isT1 ? '#f59e0b' : isT2 ? '#22d3ee' : isSelected ? '#e2e8f0' : '#64748b',
                  weight: isSelected || isT1 || isT2 ? 2 : 1,
                  dashArray: isT1 || isT2 ? undefined : '4 4',
                  fillOpacity: 0.04,
                }}
                eventHandlers={{
                  click: () => onSelectScene(scene),
                }}
              >
                <Tooltip sticky>
                  <div className="font-mono text-[11px]">
                    <div>{scene.id}</div>
                    <div>
                      {scene.acquisitionDate} • {formatBboxShort(scene.bbox)}
                    </div>
                  </div>
                </Tooltip>
              </Rectangle>
            )
          })}

          {/* Analyzed Satellite Scene ImageOverlay (T1 or T2) */}
          {activeImageUrl && activeImageBounds && (
            <ImageOverlay
              key={`${analyzedLayer}-${activeImageUrl.slice(0, 64)}`}
              url={activeImageUrl}
              bounds={activeImageBounds}
              opacity={sceneOverlayOpacity}
            />
          )}

          {/* GeoJSON Change Detection Overlay */}
          {showGeoJsonOverlay && filteredGeoJson && (
            <GeoJSON
              key={geoJsonLayerKey}
              data={filteredGeoJson}
              style={(feature) => styleFeature(feature as unknown as ChangeFeature)}
              onEachFeature={(feature, layer) =>
                handleEachFeature(feature as unknown as ChangeFeature, layer)
              }
            />
          )}
        </MapContainer>

        {/* Bottom-Left Map Legend Overlay */}
        <div className="pointer-events-none absolute bottom-3 left-3 z-[400] flex flex-wrap items-center gap-3 rounded border border-slate-700/80 bg-slate-950/85 px-2.5 py-1.5 font-mono text-[10px] text-slate-300 backdrop-blur-xs">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-xs bg-amber-400" />
            Selected / T1
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-xs bg-cyan-400" />
            Change ≥ 85% / T2
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-xs bg-sky-400" />
            Change ≥ 65%
          </span>
          <span className="text-slate-500">
            Thresh: {confidenceThreshold.toFixed(2)}
          </span>
        </div>
      </div>
    </div>
  )
}
