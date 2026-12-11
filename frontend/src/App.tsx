import { useCallback, useMemo, useRef, useState } from 'react'
import {
  Columns2,
  Database,
  Layers,
  Map as MapIcon,
  Radio,
  SplitSquareHorizontal,
} from 'lucide-react'
import { InspectorPanel } from './components/InspectorPanel'
import { MapViewport } from './components/MapViewport'
import { SearchPanel } from './components/SearchPanel'
import { SwipeCompare } from './components/SwipeCompare'
import { buildMockComparison, DEFAULT_AOI_BBOX, MOCK_SCENES } from './data/mockData'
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
  DataSourceMode,
  LeafletBoundsTuple,
  SatelliteScene,
  SearchFilters,
  WorkspaceViewMode,
} from './types'
import { getGeometryBounds } from './utils/geo'

const INITIAL_FILTERS: SearchFilters = {
  query: '',
  startDate: '',
  endDate: '',
  aoiEnabled: false,
  aoiBbox: DEFAULT_AOI_BBOX,
  topK: 12,
}

export function App() {
  const [dataMode, setDataMode] = useState<DataSourceMode>('mock')
  const [backendStatus, setBackendStatus] = useState<{
    checked: boolean
    ok: boolean
    message: string
  }>({
    checked: false,
    ok: false,
    message: 'Mock mode active',
  })

  const [viewMode, setViewMode] = useState<WorkspaceViewMode>('split')
  const [filters, setFilters] = useState<SearchFilters>(INITIAL_FILTERS)
  const [scenes, setScenes] = useState<SatelliteScene[]>(() => MOCK_SCENES)
  const [searchLoading, setSearchLoading] = useState<boolean>(false)
  const [searchError, setSearchError] = useState<string | null>(null)

  const [selectedScene, setSelectedScene] = useState<SatelliteScene | null>(MOCK_SCENES[1] ?? null)
  const [t1Scene, setT1Scene] = useState<SatelliteScene | null>(MOCK_SCENES[0] ?? null)
  const [t2Scene, setT2Scene] = useState<SatelliteScene | null>(MOCK_SCENES[1] ?? null)

  const [comparison, setComparison] = useState<ComparisonAnalysis | null>(() =>
    MOCK_SCENES[0] && MOCK_SCENES[1]
      ? buildMockComparison(MOCK_SCENES[0], MOCK_SCENES[1], 0.5)
      : null,
  )
  const [comparisonLoading, setComparisonLoading] = useState<boolean>(false)
  const [comparisonError, setComparisonError] = useState<string | null>(null)

  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.5)
  const [showGeoJsonOverlay, setShowGeoJsonOverlay] = useState<boolean>(true)
  const [geoJsonOpacity, setGeoJsonOpacity] = useState<number>(0.75)
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>('CHG-BLR-01')

  const [fitRequestToken, setFitRequestToken] = useState<number>(0)
  const [focusBoundsOverride, setFocusBoundsOverride] = useState<LeafletBoundsTuple | null>(null)
  const currentMapBboxRef = useRef<BoundingBox | null>(null)
  const [hasMapBounds, setHasMapBounds] = useState<boolean>(false)

  const executeSearch = useCallback(
    async (activeFilters: SearchFilters, activeMode: DataSourceMode) => {
      setSearchLoading(true)
      setSearchError(null)
      try {
        const result = await searchScenes(activeFilters, activeMode)
        setScenes(result)
      } catch (err) {
        setSearchError(formatApiError(err))
        setScenes([])
      } finally {
        setSearchLoading(false)
      }
    },
    [],
  )

  const executeComparison = useCallback(
    async (
      beforeScene: SatelliteScene,
      afterScene: SatelliteScene,
      threshold: number,
      activeMode: DataSourceMode,
    ) => {
      setComparisonLoading(true)
      setComparisonError(null)
      try {
        const analysis = await runComparison(beforeScene, afterScene, threshold, activeMode)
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

  const handleModeSwitch = async (nextMode: DataSourceMode) => {
    setDataMode(nextMode)
    if (nextMode === 'live') {
      const health = await checkBackendHealth()
      setBackendStatus({
        checked: true,
        ok: health.ok,
        message: health.ok ? `Connected (${getApiBaseUrl()})` : health.statusText,
      })
      void executeSearch(filters, 'live')
    } else {
      setBackendStatus({
        checked: false,
        ok: false,
        message: 'Mock mode active',
      })
      setSearchError(null)
      setComparisonError(null)
      void executeSearch(filters, 'mock')
      if (t1Scene && t2Scene) {
        void executeComparison(t1Scene, t2Scene, confidenceThreshold, 'mock')
      }
    }
  }

  const handleSearch = (overrideFilters?: SearchFilters) => {
    void executeSearch(overrideFilters ?? filters, dataMode)
  }

  const handleResetFilters = () => {
    setFilters(INITIAL_FILTERS)
    void executeSearch(INITIAL_FILTERS, dataMode)
  }

  const handleSelectScene = (scene: SatelliteScene) => {
    setSelectedScene(scene)
    setFocusBoundsOverride(null)
    setFitRequestToken((n) => n + 1)

    // In mock mode, if user selects a scene from a different site, auto-pair its site dates for smooth exploration.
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
        void executeComparison(before, after, confidenceThreshold, dataMode)
      }
    }
  }

  const handleAssignT1 = (scene: SatelliteScene) => {
    setT1Scene(scene)
    setSelectedScene(scene)
    if (t2Scene && t2Scene.id !== scene.id) {
      void executeComparison(scene, t2Scene, confidenceThreshold, dataMode)
    }
  }

  const handleAssignT2 = (scene: SatelliteScene) => {
    setT2Scene(scene)
    setSelectedScene(scene)
    if (t1Scene && t1Scene.id !== scene.id) {
      void executeComparison(t1Scene, scene, confidenceThreshold, dataMode)
    }
  }

  const handleSwapPair = () => {
    if (!t1Scene || !t2Scene) return
    const nextT1 = t2Scene
    const nextT2 = t1Scene
    setT1Scene(nextT1)
    setT2Scene(nextT2)
    void executeComparison(nextT1, nextT2, confidenceThreshold, dataMode)
  }

  const handleRunComparison = () => {
    if (!t1Scene || !t2Scene || t1Scene.id === t2Scene.id) return
    void executeComparison(t1Scene, t2Scene, confidenceThreshold, dataMode)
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
    void executeSearch(next, dataMode)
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

        {/* Data Source Mode Switch (Mock vs Live FastAPI) */}
        <div className="flex items-center gap-2">
          <div
            className="hidden items-center gap-1.5 font-mono text-[10px] text-slate-400 xl:flex"
            title={backendStatus.message}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                dataMode === 'mock'
                  ? 'bg-amber-400'
                  : backendStatus.ok
                    ? 'bg-emerald-400'
                    : 'bg-rose-400'
              }`}
            />
            <span className="max-w-[180px] truncate">{backendStatus.message}</span>
          </div>

          <div className="flex overflow-hidden rounded border border-slate-700 bg-slate-900 p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => void handleModeSwitch('mock')}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-medium transition-colors ${
                dataMode === 'mock'
                  ? 'bg-amber-500/20 text-amber-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Database className="h-3 w-3" />
              Mock
            </button>
            <button
              type="button"
              onClick={() => void handleModeSwitch('live')}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-medium transition-colors ${
                dataMode === 'live'
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Radio className="h-3 w-3" />
              Live API
            </button>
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
