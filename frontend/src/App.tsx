import axios from 'axios'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Columns2,
  Layers,
  Map as MapIcon,
  PanelLeft,
  PanelRight,
  Printer,
  SplitSquareHorizontal,
} from 'lucide-react'
import { InspectorPanel } from './components/InspectorPanel'
import { MapViewport } from './components/MapViewport'
import { SearchPanel } from './components/SearchPanel'
import { SwipeCompare } from './components/SwipeCompare'
import {
  checkBackendHealth,
  formatApiError,
  getApiBaseUrl,
  runComparison,
  searchScenes,
} from './services/api'
import type {
  BoundingBox,
  ComparisonAnalysis,
  LeafletBoundsTuple,
  SatelliteScene,
  SearchFilters,
  WorkspaceViewMode,
} from './types'
import {
  clampTileSpanKm,
  getGeometryBounds,
  RECOMMENDED_TILE_SPAN_KM,
} from './utils/geo'
import { printComparisonReport } from './utils/reportPrint'

const DEFAULT_AOI_BBOX: BoundingBox = [77.55, 12.92, 77.65, 13.02]

const INITIAL_FILTERS: SearchFilters = {
  query: '',
  startDate: '',
  endDate: '',
  maxCloudCover: 25,
  tileSpanKm: RECOMMENDED_TILE_SPAN_KM,
  aoiEnabled: false,
  aoiBbox: DEFAULT_AOI_BBOX,
  topK: 24,
}

export function App() {
  const [backendStatus, setBackendStatus] = useState<{
    checked: boolean
    ok: boolean
    message: string
  }>({
    checked: false,
    ok: false,
    message: `Connecting to ${getApiBaseUrl()}...`,
  })

  const [viewMode, setViewMode] = useState<WorkspaceViewMode>('map')
  const [filters, setFilters] = useState<SearchFilters>(INITIAL_FILTERS)
  const [scenes, setScenes] = useState<SatelliteScene[]>([])
  const [searchLoading, setSearchLoading] = useState<boolean>(false)
  const [searchError, setSearchError] = useState<string | null>(null)

  const [selectedScene, setSelectedScene] = useState<SatelliteScene | null>(null)
  const [t1Scene, setT1Scene] = useState<SatelliteScene | null>(null)
  const [t2Scene, setT2Scene] = useState<SatelliteScene | null>(null)

  const [comparison, setComparison] = useState<ComparisonAnalysis | null>(null)
  const [comparisonLoading, setComparisonLoading] = useState<boolean>(false)
  const [comparisonError, setComparisonError] = useState<string | null>(null)

  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.5)
  const [showGeoJsonOverlay, setShowGeoJsonOverlay] = useState<boolean>(true)
  const [geoJsonOpacity, setGeoJsonOpacity] = useState<number>(0.75)
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null)

  const [fitRequestToken, setFitRequestToken] = useState<number>(0)
  const [focusBoundsOverride, setFocusBoundsOverride] = useState<LeafletBoundsTuple | null>(null)
  const [showSearchPanel, setShowSearchPanel] = useState<boolean>(true)
  const [showInspectorPanel, setShowInspectorPanel] = useState<boolean>(true)
  const currentMapBboxRef = useRef<BoundingBox | null>(null)
  const searchAbortRef = useRef<AbortController | null>(null)
  const compareAbortRef = useRef<AbortController | null>(null)
  const [hasMapBounds, setHasMapBounds] = useState<boolean>(false)

  const executeComparison = useCallback(
    async (
      beforeScene: SatelliteScene,
      afterScene: SatelliteScene,
      threshold: number,
    ) => {
      compareAbortRef.current?.abort()
      const controller = new AbortController()
      compareAbortRef.current = controller

      setComparisonLoading(true)
      setComparisonError(null)
      try {
        const analysis = await runComparison(beforeScene, afterScene, threshold, controller.signal)
        if (controller.signal.aborted) return
        setComparison(analysis)
        const firstRegion =
          analysis.geojson?.features.find(
            (f) => f.properties.confidence === null || f.properties.confidence >= threshold,
          )?.properties.regionId ?? null
        setSelectedRegionId(firstRegion)
        setFocusBoundsOverride(null)
        setFitRequestToken((n) => n + 1)
      } catch (err) {
        if (axios.isCancel(err) || controller.signal.aborted) return
        setComparisonError(formatApiError(err))
        setComparison(null)
        setSelectedRegionId(null)
      } finally {
        if (!controller.signal.aborted) {
          setComparisonLoading(false)
        }
      }
    },
    [],
  )

  const executeSearch = useCallback(
    async (activeFilters: SearchFilters): Promise<SatelliteScene[]> => {
      searchAbortRef.current?.abort()
      const controller = new AbortController()
      searchAbortRef.current = controller

      setSearchLoading(true)
      setSearchError(null)
      try {
        const result = await searchScenes(activeFilters, controller.signal)
        if (controller.signal.aborted) return []
        setScenes(result)
        return result
      } catch (err) {
        if (axios.isCancel(err) || controller.signal.aborted) return []
        setSearchError(formatApiError(err))
        setScenes([])
        return []
      } finally {
        if (!controller.signal.aborted) {
          setSearchLoading(false)
        }
      }
    },
    [],
  )

  const selectTopPairFromResults = useCallback(
    (resultList: SatelliteScene[], threshold: number) => {
      if (resultList.length === 0) return
      const counts = new Map<string, SatelliteScene[]>()
      for (const s of resultList) {
        const list = counts.get(s.locationKey) ?? []
        list.push(s)
        counts.set(s.locationKey, list)
      }
      const pairedGroup = Array.from(counts.values()).find((group) => group.length >= 2)
      if (!pairedGroup) return
      const sorted = [...pairedGroup].sort((a, b) =>
        a.acquisitionDate.localeCompare(b.acquisitionDate),
      )
      const before = sorted[0]
      const after = sorted[sorted.length - 1]
      setSelectedScene(after)
      setT1Scene(before)
      setT2Scene(after)
      if (before.id !== after.id) {
        void executeComparison(before, after, threshold)
      }
    },
    [executeComparison],
  )

  useEffect(() => {
    let active = true
    const initLiveWorkbench = async () => {
      const health = await checkBackendHealth()
      if (!active) return
      setBackendStatus({
        checked: true,
        ok: health.ok,
        message: health.ok ? `Connected to ${getApiBaseUrl()}` : health.statusText,
      })

      const initialScenes = await executeSearch(INITIAL_FILTERS)
      if (!active || initialScenes.length === 0) return
      selectTopPairFromResults(initialScenes, 0.5)
    }

    void initLiveWorkbench()
    return () => {
      active = false
    }
  }, [executeSearch, selectTopPairFromResults])

  const handleSearch = (overrideFilters?: SearchFilters) => {
    void executeSearch(overrideFilters ?? filters).then((result) => {
      if (result.length > 0) {
        selectTopPairFromResults(result, confidenceThreshold)
      }
    })
  }

  const handleResetFilters = () => {
    setFilters(INITIAL_FILTERS)
    void executeSearch(INITIAL_FILTERS).then((result) => {
      if (result.length > 0) {
        selectTopPairFromResults(result, confidenceThreshold)
      }
    })
  }

  const handleSelectScene = (scene: SatelliteScene) => {
    setSelectedScene(scene)
    setFocusBoundsOverride(null)
    setFitRequestToken((n) => n + 1)

    const alreadyInActiveSite =
      t1Scene?.locationKey === scene.locationKey || t2Scene?.locationKey === scene.locationKey
    if (!alreadyInActiveSite) {
      const sameSite = scenes
        .filter((s) => s.locationKey === scene.locationKey)
        .sort((a, b) => a.acquisitionDate.localeCompare(b.acquisitionDate))
      if (sameSite.length >= 2) {
        const before = sameSite[0]
        const after = sameSite[sameSite.length - 1]
        setT1Scene(before)
        setT2Scene(after)
        void executeComparison(before, after, confidenceThreshold)
      }
    }
  }

  const handleAssignT1 = (scene: SatelliteScene) => {
    setT1Scene(scene)
    setSelectedScene(scene)
    setFocusBoundsOverride(null)
    setFitRequestToken((n) => n + 1)

    let nextT2 = t2Scene
    if (!nextT2 || nextT2.locationKey !== scene.locationKey || nextT2.id === scene.id) {
      const sameSite = scenes
        .filter((s) => s.locationKey === scene.locationKey && s.id !== scene.id)
        .sort((a, b) => a.acquisitionDate.localeCompare(b.acquisitionDate))
      const pairedAfter = sameSite[sameSite.length - 1] ?? null
      if (pairedAfter) {
        nextT2 = pairedAfter
        setT2Scene(pairedAfter)
      }
    }

    if (nextT2 && nextT2.id !== scene.id) {
      void executeComparison(scene, nextT2, confidenceThreshold)
    }
  }

  const handleAssignT2 = (scene: SatelliteScene) => {
    setT2Scene(scene)
    setSelectedScene(scene)
    setFocusBoundsOverride(null)
    setFitRequestToken((n) => n + 1)

    let nextT1 = t1Scene
    if (!nextT1 || nextT1.locationKey !== scene.locationKey || nextT1.id === scene.id) {
      const sameSite = scenes
        .filter((s) => s.locationKey === scene.locationKey && s.id !== scene.id)
        .sort((a, b) => a.acquisitionDate.localeCompare(b.acquisitionDate))
      const pairedBefore = sameSite[0] ?? null
      if (pairedBefore) {
        nextT1 = pairedBefore
        setT1Scene(pairedBefore)
      }
    }

    if (nextT1 && nextT1.id !== scene.id) {
      void executeComparison(nextT1, scene, confidenceThreshold)
    }
  }

  const handleSwapPair = () => {
    if (!t1Scene || !t2Scene) return
    const nextT1 = t2Scene
    const nextT2 = t1Scene
    setT1Scene(nextT1)
    setT2Scene(nextT2)
    void executeComparison(nextT1, nextT2, confidenceThreshold)
  }

  const handleRunComparison = () => {
    if (!t1Scene || !t2Scene || t1Scene.id === t2Scene.id) return
    void executeComparison(t1Scene, t2Scene, confidenceThreshold)
  }

  const handleSelectRegion = (regionId: string | null) => {
    setSelectedRegionId(regionId)
    if (!regionId || !comparison?.geojson) {
      setFocusBoundsOverride(null)
      return
    }
    const feature = comparison.geojson.features.find((f) => f.properties.regionId === regionId)
    if (feature) {
      const bounds = getGeometryBounds(feature.geometry)
      if (bounds) {
        setFocusBoundsOverride(bounds)
        setFitRequestToken((n) => n + 1)
      }
    }
  }

  const handleMapBoundsChange = useCallback((bbox: BoundingBox) => {
    currentMapBboxRef.current = bbox
    setHasMapBounds(true)
  }, [])

  const handleCaptureMapAoi = () => {
    if (!currentMapBboxRef.current) return
    const next: SearchFilters = {
      ...filters,
      aoiEnabled: true,
      aoiBbox: currentMapBboxRef.current,
    }
    setFilters(next)
    void executeSearch(next).then((result) => {
      if (result.length > 0) {
        selectTopPairFromResults(result, confidenceThreshold)
      }
    })
  }

  const handlePickMapTile = (bbox: BoundingBox) => {
    const next: SearchFilters = {
      ...filters,
      query: '',
      aoiEnabled: true,
      aoiBbox: bbox,
    }
    setFilters(next)
    void executeSearch(next).then((result) => {
      if (result.length > 0) {
        selectTopPairFromResults(result, confidenceThreshold)
      }
    })
  }

  const handleTileSpanChange = (spanKm: number, triggerSearch = false) => {
    const clamped = clampTileSpanKm(spanKm)
    const next: SearchFilters = { ...filters, tileSpanKm: clamped }
    setFilters(next)
    if (triggerSearch && next.query.trim()) {
      void executeSearch(next).then((result) => {
        if (result.length > 0) {
          selectTopPairFromResults(result, confidenceThreshold)
        }
      })
    }
  }

  const handleRequestFitBounds = () => {
    setFocusBoundsOverride(null)
    setFitRequestToken((n) => n + 1)
  }

  const swipeProps = useMemo(
    () => ({
      beforeUrl: comparison?.t1ImageUrl ?? t1Scene?.imageUrl ?? null,
      afterUrl: comparison?.t2ImageUrl ?? t2Scene?.imageUrl ?? null,
      maskOverlayUrl: comparison?.maskOverlayUrl ?? null,
      beforeLabel: t1Scene ? `Before • ${t1Scene.acquisitionDate}` : 'Before',
      afterLabel: t2Scene ? `After • ${t2Scene.acquisitionDate}` : 'After',
      beforeId: t1Scene?.id,
      afterId: t2Scene?.id,
    }),
    [comparison, t1Scene, t2Scene],
  )

  const statusLabel = !backendStatus.checked
    ? 'Connecting...'
    : backendStatus.ok
      ? 'Service Ready'
      : 'Service Offline'

  return (
    <div className="flex min-h-screen w-full flex-col overflow-x-hidden bg-slate-950 text-slate-100 md:h-screen md:overflow-hidden">
      {/* Top Workstation Header */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-slate-800/80 bg-slate-950 px-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={() => setShowSearchPanel((v) => !v)}
            title={showSearchPanel ? 'Hide search sidebar' : 'Show search sidebar'}
            className={`hidden h-8 w-8 shrink-0 items-center justify-center rounded-md border transition-colors lg:inline-flex ${
              showSearchPanel
                ? 'border-slate-700/80 bg-slate-900 text-cyan-300'
                : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
            }`}
          >
            <PanelLeft className="h-4 w-4" />
          </button>
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-cyan-500/12 ring-1 ring-cyan-500/35">
            <Layers className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="min-w-0">
            <h1 className="truncate text-sm font-semibold tracking-tight text-slate-100">
              Satellite Image Search &amp; Change Analysis
            </h1>
          </div>
        </div>

        {/* Center Workspace View Mode Switcher */}
        <div
          className="hidden items-center gap-1 rounded-lg bg-slate-900 p-1 ring-1 ring-slate-800 sm:flex"
          role="tablist"
          aria-label="Workspace view mode"
        >
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === 'map'}
            onClick={() => setViewMode('map')}
            title="Full interactive map with imagery and change overlays"
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              viewMode === 'map'
                ? 'bg-slate-800 text-cyan-300 shadow-xs'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <MapIcon className="h-3.5 w-3.5" />
            Map
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === 'swipe'}
            onClick={() => setViewMode('swipe')}
            title="Compare Before and After images with a draggable divider"
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              viewMode === 'swipe'
                ? 'bg-slate-800 text-cyan-300 shadow-xs'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <SplitSquareHorizontal className="h-3.5 w-3.5" />
            Swipe Compare
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === 'split'}
            onClick={() => setViewMode('split')}
            title="View the interactive map and swipe comparison side by side"
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              viewMode === 'split'
                ? 'bg-slate-800 text-cyan-300 shadow-xs'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Columns2 className="h-3.5 w-3.5" />
            Side-by-Side
          </button>
        </div>

        {/* Clean Service Status Pill + Print Report + Inspector Toggle */}
        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            disabled={!comparison}
            onClick={() => {
              if (!comparison) return
              printComparisonReport({
                comparison,
                t1Scene,
                t2Scene,
                confidenceThreshold,
              })
            }}
            title="Print or save the current change analysis report as PDF"
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-xs font-medium text-cyan-300 transition-colors hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Printer className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Print PDF</span>
          </button>
          <div
            className="flex items-center gap-2 rounded-full bg-slate-900/90 px-2.5 py-1 text-xs text-slate-300 ring-1 ring-slate-800"
            title={backendStatus.message}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                !backendStatus.checked
                  ? 'bg-amber-400'
                  : backendStatus.ok
                    ? 'bg-emerald-400'
                    : 'bg-rose-400'
              }`}
            />
            <span className="hidden font-medium sm:inline">{statusLabel}</span>
          </div>
          <button
            type="button"
            onClick={() => setShowInspectorPanel((v) => !v)}
            title={showInspectorPanel ? 'Hide change inspector' : 'Show change inspector'}
            className={`hidden h-8 w-8 shrink-0 items-center justify-center rounded-md border transition-colors lg:inline-flex ${
              showInspectorPanel
                ? 'border-slate-700/80 bg-slate-900 text-cyan-300'
                : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
            }`}
          >
            <PanelRight className="h-4 w-4" />
          </button>
        </div>
      </header>

      {/* Mobile View Mode Bar */}
      <div className="flex items-center justify-center gap-1 border-b border-slate-800 bg-slate-900/60 p-2 sm:hidden">
        {(['map', 'swipe', 'split'] as const).map((mode) => (
          <button
            key={mode}
            type="button"
            onClick={() => setViewMode(mode)}
            className={`rounded-md px-3 py-1.5 text-xs font-medium ${
              viewMode === mode
                ? 'bg-slate-800 text-cyan-300'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            {mode === 'map' ? 'Map' : mode === 'swipe' ? 'Swipe Compare' : 'Side-by-Side'}
          </button>
        ))}
      </div>

      {/* Main 3-Pane Geospatial Workbench */}
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden lg:flex-row">
        {/* Left Sidebar: SearchPanel */}
        {showSearchPanel && (
          <SearchPanel
          filters={filters}
          results={scenes}
          loading={searchLoading}
          error={searchError}
          selectedSceneId={selectedScene?.id ?? null}
          t1Scene={t1Scene}
          t2Scene={t2Scene}
          comparisonLoading={comparisonLoading}
          canCaptureMapAoi={hasMapBounds}
          onFiltersChange={setFilters}
          onSearch={handleSearch}
          onResetFilters={handleResetFilters}
          onSelectScene={handleSelectScene}
          onAssignT1={handleAssignT1}
          onAssignT2={handleAssignT2}
          onSwapPair={handleSwapPair}
          onRunComparison={handleRunComparison}
          onCaptureMapAoi={handleCaptureMapAoi}
        />
        )}

        {/* Center Main Canvas: MapViewport & SwipeCompare */}
        <main className="flex min-h-[380px] min-w-0 flex-1 flex-col overflow-hidden bg-slate-950 md:min-h-0">
          {viewMode === 'map' && (
            <div className="min-h-0 flex-1">
              <MapViewport
                scenes={scenes}
                selectedScene={selectedScene}
                t1Scene={t1Scene}
                t2Scene={t2Scene}
                comparison={comparison}
                selectedRegionId={selectedRegionId}
                confidenceThreshold={confidenceThreshold}
                showGeoJsonOverlay={showGeoJsonOverlay}
                geoJsonOpacity={geoJsonOpacity}
                aoiEnabled={filters.aoiEnabled}
                aoiBbox={filters.aoiBbox}
                tileSpanKm={filters.tileSpanKm}
                fitRequestToken={fitRequestToken}
                focusBoundsOverride={focusBoundsOverride}
                onToggleGeoJsonOverlay={setShowGeoJsonOverlay}
                onGeoJsonOpacityChange={setGeoJsonOpacity}
                onTileSpanChange={(spanKm) => handleTileSpanChange(spanKm, false)}
                onSelectScene={handleSelectScene}
                onSelectRegion={handleSelectRegion}
                onMapBoundsChange={handleMapBoundsChange}
                onRequestFitBounds={handleRequestFitBounds}
                onPickMapTile={handlePickMapTile}
              />
            </div>
          )}

          {viewMode === 'swipe' && (
            <div className="min-h-0 flex-1">
              <SwipeCompare {...swipeProps} />
            </div>
          )}

          {viewMode === 'split' && (
            <div className="grid min-h-0 flex-1 grid-cols-1 grid-rows-[1.3fr_1fr] xl:grid-cols-[1.4fr_1fr] xl:grid-rows-1">
              <div className="min-h-[260px] min-w-0 border-b border-slate-800/80 xl:border-r xl:border-b-0">
                <MapViewport
                  scenes={scenes}
                  selectedScene={selectedScene}
                  t1Scene={t1Scene}
                  t2Scene={t2Scene}
                  comparison={comparison}
                  selectedRegionId={selectedRegionId}
                  confidenceThreshold={confidenceThreshold}
                  showGeoJsonOverlay={showGeoJsonOverlay}
                  geoJsonOpacity={geoJsonOpacity}
                  aoiEnabled={filters.aoiEnabled}
                  aoiBbox={filters.aoiBbox}
                  tileSpanKm={filters.tileSpanKm}
                  fitRequestToken={fitRequestToken}
                  focusBoundsOverride={focusBoundsOverride}
                  onToggleGeoJsonOverlay={setShowGeoJsonOverlay}
                  onGeoJsonOpacityChange={setGeoJsonOpacity}
                  onTileSpanChange={(spanKm) => handleTileSpanChange(spanKm, false)}
                  onSelectScene={handleSelectScene}
                  onSelectRegion={handleSelectRegion}
                  onMapBoundsChange={handleMapBoundsChange}
                  onRequestFitBounds={handleRequestFitBounds}
                  onPickMapTile={handlePickMapTile}
                />
              </div>
              <div className="min-h-[260px] min-w-0">
                <SwipeCompare {...swipeProps} />
              </div>
            </div>
          )}
        </main>

        {/* Right Sidebar: InspectorPanel */}
        {showInspectorPanel && (
          <InspectorPanel
            comparison={comparison}
            t1Scene={t1Scene}
            t2Scene={t2Scene}
            loading={comparisonLoading}
            error={comparisonError}
            confidenceThreshold={confidenceThreshold}
            selectedRegionId={selectedRegionId}
            onThresholdChange={setConfidenceThreshold}
            onSelectRegion={handleSelectRegion}
            onRetryComparison={handleRunComparison}
          />
        )}
      </div>
    </div>
  )
}

export default App
