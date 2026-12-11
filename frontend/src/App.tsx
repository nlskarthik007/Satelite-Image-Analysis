import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Columns2,
  Layers,
  Map as MapIcon,
  Radio,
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
import { getGeometryBounds } from './utils/geo'

const DEFAULT_AOI_BBOX: BoundingBox = [77.55, 12.92, 77.65, 13.02]

const INITIAL_FILTERS: SearchFilters = {
  query: '',
  startDate: '',
  endDate: '',
  aoiEnabled: false,
  aoiBbox: DEFAULT_AOI_BBOX,
  topK: 12,
}

export function App() {
  const [backendStatus, setBackendStatus] = useState<{
    checked: boolean
    ok: boolean
    message: string
  }>({
    checked: false,
    ok: false,
    message: `Connecting (${getApiBaseUrl()})...`,
  })

  const [viewMode, setViewMode] = useState<WorkspaceViewMode>('split')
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
  const currentMapBboxRef = useRef<BoundingBox | null>(null)
  const [hasMapBounds, setHasMapBounds] = useState<boolean>(false)

  const executeComparison = useCallback(
    async (
      beforeScene: SatelliteScene,
      afterScene: SatelliteScene,
      threshold: number,
    ) => {
      setComparisonLoading(true)
      setComparisonError(null)
      try {
        const analysis = await runComparison(beforeScene, afterScene, threshold)
        setComparison(analysis)
        const firstRegion =
          analysis.geojson?.features.find(
            (f) => f.properties.confidence === null || f.properties.confidence >= threshold,
          )?.properties.regionId ?? null
        setSelectedRegionId(firstRegion)
        setFocusBoundsOverride(null)
        setFitRequestToken((n) => n + 1)
      } catch (err) {
        setComparisonError(formatApiError(err))
        setComparison(null)
        setSelectedRegionId(null)
      } finally {
        setComparisonLoading(false)
      }
    },
    [],
  )

  const executeSearch = useCallback(
    async (activeFilters: SearchFilters): Promise<SatelliteScene[]> => {
      setSearchLoading(true)
      setSearchError(null)
      try {
        const result = await searchScenes(activeFilters)
        setScenes(result)
        return result
      } catch (err) {
        setSearchError(formatApiError(err))
        setScenes([])
        return []
      } finally {
        setSearchLoading(false)
      }
    },
    [],
  )

  useEffect(() => {
    let active = true
    const initLiveWorkbench = async () => {
      const health = await checkBackendHealth()
      if (!active) return
      setBackendStatus({
        checked: true,
        ok: health.ok,
        message: health.ok ? `Connected (${getApiBaseUrl()})` : health.statusText,
      })

      const initialScenes = await executeSearch(INITIAL_FILTERS)
      if (!active || initialScenes.length === 0) return

      const counts = new Map<string, SatelliteScene[]>()
      for (const s of initialScenes) {
        const list = counts.get(s.locationKey) ?? []
        list.push(s)
        counts.set(s.locationKey, list)
      }
      const pairedGroup = Array.from(counts.values()).find((group) => group.length >= 2)
      const before = pairedGroup ? pairedGroup[0] : initialScenes[0]
      const after = pairedGroup
        ? pairedGroup[pairedGroup.length - 1]
        : initialScenes[1] ?? initialScenes[0]

      setSelectedScene(after)
      setT1Scene(before)
      setT2Scene(after)
      if (before && after && before.id !== after.id) {
        void executeComparison(before, after, 0.5)
      }
    }

    void initLiveWorkbench()
    return () => {
      active = false
    }
  }, [executeComparison, executeSearch])

  const handleSearch = (overrideFilters?: SearchFilters) => {
    void executeSearch(overrideFilters ?? filters)
  }

  const handleResetFilters = () => {
    setFilters(INITIAL_FILTERS)
    void executeSearch(INITIAL_FILTERS)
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
    if (t2Scene && t2Scene.id !== scene.id) {
      void executeComparison(scene, t2Scene, confidenceThreshold)
    }
  }

  const handleAssignT2 = (scene: SatelliteScene) => {
    setT2Scene(scene)
    setSelectedScene(scene)
    if (t1Scene && t1Scene.id !== scene.id) {
      void executeComparison(t1Scene, scene, confidenceThreshold)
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
    void executeSearch(next)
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
      beforeLabel: t1Scene ? `Before • ${t1Scene.acquisitionDate}` : 'Before (T1)',
      afterLabel: t2Scene ? `After • ${t2Scene.acquisitionDate}` : 'After (T2)',
      beforeId: t1Scene?.id,
      afterId: t2Scene?.id,
    }),
    [comparison, t1Scene, t2Scene],
  )

  return (
    <div className="flex min-h-screen w-full flex-col bg-slate-950 text-slate-100 lg:h-screen lg:overflow-hidden">
      {/* Top Workstation Header */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-slate-800/90 bg-slate-950 px-3.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded border border-cyan-500/40 bg-cyan-500/10">
            <Layers className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="min-w-0">
            <h1 className="truncate text-xs font-semibold tracking-tight text-slate-100 sm:text-sm">
              Satellite Image Search &amp; Change Analysis
            </h1>
          </div>
        </div>

        {/* Center Workspace View Mode Switcher */}
        <div className="hidden items-center gap-1 rounded border border-slate-800 bg-slate-900 p-0.5 sm:flex">
          <button
            type="button"
            onClick={() => setViewMode('map')}
            className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
              viewMode === 'map'
                ? 'bg-slate-800 text-cyan-300'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <MapIcon className="h-3.5 w-3.5" />
            Map
          </button>
          <button
            type="button"
            onClick={() => setViewMode('split')}
            className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
              viewMode === 'split'
                ? 'bg-slate-800 text-cyan-300'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Columns2 className="h-3.5 w-3.5" />
            Split View
          </button>
          <button
            type="button"
            onClick={() => setViewMode('swipe')}
            className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
              viewMode === 'swipe'
                ? 'bg-slate-800 text-cyan-300'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <SplitSquareHorizontal className="h-3.5 w-3.5" />
            Swipe Compare
          </button>
        </div>

        {/* Live FastAPI Status */}
        <div className="flex items-center gap-2">
          <div
            className="flex items-center gap-1.5 rounded border border-slate-800 bg-slate-900 px-2.5 py-1 font-mono text-[10px] text-slate-300"
            title={backendStatus.message}
          >
            <Radio className={`h-3 w-3 ${backendStatus.ok ? 'text-emerald-400' : 'text-rose-400'}`} />
            <span className="max-w-[200px] truncate">{backendStatus.message}</span>
          </div>
        </div>
      </header>

      {/* Mobile View Mode Bar */}
      <div className="flex items-center justify-center gap-1 border-b border-slate-800 bg-slate-900/70 p-1.5 sm:hidden">
        {(['map', 'split', 'swipe'] as const).map((mode) => (
          <button
            key={mode}
            type="button"
            onClick={() => setViewMode(mode)}
            className={`rounded px-3 py-1 text-xs font-medium capitalize ${
              viewMode === mode ? 'bg-slate-800 text-cyan-300' : 'text-slate-400'
            }`}
          >
            {mode === 'split' ? 'Split View' : mode === 'swipe' ? 'Swipe' : 'Map'}
          </button>
        ))}
      </div>

      {/* Main 3-Pane Geospatial Workbench */}
      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        {/* Left Sidebar: SearchPanel */}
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

        {/* Center Main Canvas: MapViewport & SwipeCompare */}
        <main className="flex min-h-[480px] min-w-0 flex-1 flex-col bg-slate-950 lg:min-h-0">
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
                fitRequestToken={fitRequestToken}
                focusBoundsOverride={focusBoundsOverride}
                onToggleGeoJsonOverlay={setShowGeoJsonOverlay}
                onGeoJsonOpacityChange={setGeoJsonOpacity}
                onSelectScene={handleSelectScene}
                onSelectRegion={handleSelectRegion}
                onMapBoundsChange={handleMapBoundsChange}
                onRequestFitBounds={handleRequestFitBounds}
              />
            </div>
          )}

          {viewMode === 'swipe' && (
            <div className="min-h-0 flex-1">
              <SwipeCompare {...swipeProps} />
            </div>
          )}

          {viewMode === 'split' && (
            <div className="grid min-h-0 flex-1 grid-cols-1 grid-rows-[1.25fr_1fr] xl:grid-cols-[1.35fr_1fr] xl:grid-rows-1">
              <div className="min-h-[260px] min-w-0 border-b border-slate-800 xl:border-r xl:border-b-0">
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
                  fitRequestToken={fitRequestToken}
                  focusBoundsOverride={focusBoundsOverride}
                  onToggleGeoJsonOverlay={setShowGeoJsonOverlay}
                  onGeoJsonOpacityChange={setGeoJsonOpacity}
                  onSelectScene={handleSelectScene}
                  onSelectRegion={handleSelectRegion}
                  onMapBoundsChange={handleMapBoundsChange}
                  onRequestFitBounds={handleRequestFitBounds}
                />
              </div>
              <div className="min-h-[260px] min-w-0">
                <SwipeCompare {...swipeProps} />
              </div>
            </div>
          )}
        </main>

        {/* Right Sidebar: InspectorPanel */}
        <InspectorPanel
          comparison={comparison}
          loading={comparisonLoading}
          error={comparisonError}
          confidenceThreshold={confidenceThreshold}
          selectedRegionId={selectedRegionId}
          onThresholdChange={setConfidenceThreshold}
          onSelectRegion={handleSelectRegion}
        />
      </div>
    </div>
  )
}

export default App
