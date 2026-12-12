import { useState, type FormEvent } from 'react'
import {
  AlertCircle,
  ArrowLeftRight,
  Calendar,
  ChevronDown,
  ChevronRight,
  Cloud,
  Crosshair,
  ImageOff,
  Loader2,
  MapPin,
  Maximize2,
  Play,
  RotateCcw,
  Search,
  SlidersHorizontal,
} from 'lucide-react'
import type { BoundingBox, SatelliteScene, SearchFilters } from '../types'
import {
  clampTileSpanKm,
  estimateTilePixels,
  formatBboxDetailed,
  formatBboxShort,
  getRecommendedZoomForSpan,
  MAX_TILE_SPAN_KM,
  MIN_TILE_SPAN_KM,
  RECOMMENDED_TILE_SPAN_KM,
  TILE_SPAN_PRESETS_KM,
} from '../utils/geo'

const EXAMPLE_SEARCH_QUERIES = [
  'Hyderabad',
  'vegetation loss in bangalore 2023 to 2024',
  'Dubai',
  'built-up areas',
  '17.385, 78.486',
]

interface SearchPanelProps {
  filters: SearchFilters
  results: SatelliteScene[]
  loading: boolean
  error: string | null
  selectedSceneId: string | null
  t1Scene: SatelliteScene | null
  t2Scene: SatelliteScene | null
  comparisonLoading: boolean
  canCaptureMapAoi: boolean
  onFiltersChange: (next: SearchFilters) => void
  onSearch: (overrideFilters?: SearchFilters) => void
  onResetFilters: () => void
  onSelectScene: (scene: SatelliteScene) => void
  onAssignT1: (scene: SatelliteScene) => void
  onAssignT2: (scene: SatelliteScene) => void
  onSwapPair: () => void
  onRunComparison: () => void
  onCaptureMapAoi: () => void
}

function SceneThumbnail({ url, alt }: { url: string | null; alt: string }) {
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const failed = Boolean(url && failedUrl === url)

  if (!url || failed) {
    return (
      <div className="flex h-16 w-20 shrink-0 items-center justify-center rounded-md bg-slate-900 text-slate-600">
        <ImageOff className="h-4 w-4" />
      </div>
    )
  }

  return (
    <img
      src={url}
      alt={alt}
      onError={() => setFailedUrl(url)}
      className="h-16 w-20 shrink-0 rounded-md bg-slate-900 object-cover ring-1 ring-slate-700/60"
    />
  )
}

function formatAoiLabel(bbox: BoundingBox): string {
  return `${bbox[1].toFixed(2)}°–${bbox[3].toFixed(2)}°N, ${bbox[0].toFixed(2)}°–${bbox[2].toFixed(2)}°E`
}

export function SearchPanel({
  filters,
  results,
  loading,
  error,
  selectedSceneId,
  t1Scene,
  t2Scene,
  comparisonLoading,
  canCaptureMapAoi,
  onFiltersChange,
  onSearch,
  onResetFilters,
  onSelectScene,
  onAssignT1,
  onAssignT2,
  onSwapPair,
  onRunComparison,
  onCaptureMapAoi,
}: SearchPanelProps) {
  const [filtersOpen, setFiltersOpen] = useState<boolean>(false)

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    onSearch()
  }

  const handleExampleClick = (example: string) => {
    const next = { ...filters, query: example }
    onFiltersChange(next)
    onSearch(next)
  }

  const handleDateChange = (field: 'startDate' | 'endDate', value: string) => {
    const next = { ...filters, [field]: value }
    onFiltersChange(next)
    onSearch(next)
  }

  const handleCloudChange = (value: number) => {
    const next = { ...filters, maxCloudCover: value }
    onFiltersChange(next)
    onSearch(next)
  }

  const handleDatePreset = (startDate: string, endDate: string) => {
    const next = { ...filters, startDate, endDate }
    onFiltersChange(next)
    onSearch(next)
  }

  const handleAoiToggle = () => {
    const next = { ...filters, aoiEnabled: !filters.aoiEnabled }
    onFiltersChange(next)
    onSearch(next)
  }

  const handleTileSpanSlider = (rawValue: number) => {
    onFiltersChange({ ...filters, tileSpanKm: clampTileSpanKm(rawValue) })
  }

  const handleTileSpanPreset = (presetKm: number) => {
    const next = { ...filters, tileSpanKm: clampTileSpanKm(presetKm) }
    onFiltersChange(next)
    if (next.query.trim()) {
      onSearch(next)
    }
  }

  const tilePx = estimateTilePixels(filters.tileSpanKm)
  const recZoom = getRecommendedZoomForSpan(filters.tileSpanKm)
  const isRecommendedSpan = Math.abs(filters.tileSpanKm - RECOMMENDED_TILE_SPAN_KM) < 0.05

  const activeFilterCount =
    (filters.startDate ? 1 : 0) +
    (filters.endDate ? 1 : 0) +
    (filters.maxCloudCover !== 25 ? 1 : 0) +
    (!isRecommendedSpan ? 1 : 0) +
    (filters.aoiEnabled ? 1 : 0)

  const hasAnySearchOrFilter =
    Boolean(filters.query.trim()) || activeFilterCount > 0

  const sameSceneSelected = Boolean(t1Scene && t2Scene && t1Scene.id === t2Scene.id)

  return (
    <aside className="flex max-h-[44vh] w-full shrink-0 flex-col overflow-x-hidden border-b border-slate-800/70 bg-slate-900/50 lg:h-full lg:max-h-none lg:w-[295px] lg:border-r lg:border-b-0 xl:w-[325px]">
      {/* 1. Prominent Natural-Language Search */}
      <div className="max-h-[56%] shrink-0 space-y-2.5 overflow-y-auto border-b border-slate-800/70 p-3">
        <div className="flex items-center justify-between">
          <div className="min-w-0">
            <h2 className="text-xs font-semibold tracking-wide text-slate-100 uppercase">Find Imagery</h2>
          </div>
          {hasAnySearchOrFilter && (
            <button
              type="button"
              onClick={onResetFilters}
              title="Clear search query and all active filters"
              className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] text-slate-400 transition-colors hover:bg-slate-800 hover:text-slate-200"
            >
              <RotateCcw className="h-3 w-3" />
              Clear
            </button>
          )}
        </div>

        <form onSubmit={handleSubmit} className="flex gap-2">
          <div className="relative min-w-0 flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 h-4 w-4 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              value={filters.query}
              onChange={(e) => onFiltersChange({ ...filters, query: e.target.value })}
              placeholder="Place, coords (17.38, 78.48), or NL query..."
              aria-label="Search satellite imagery"
              className="w-full rounded-lg border border-slate-700/90 bg-slate-950 py-2 pr-3 pl-8 text-sm text-slate-100 placeholder-slate-500 transition-colors focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            title="Search indexed satellite imagery"
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
            Search
          </button>
        </form>

        {/* Example Query Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] text-slate-500">Try:</span>
          {EXAMPLE_SEARCH_QUERIES.map((example) => {
            const active = filters.query.trim().toLowerCase() === example.toLowerCase()
            return (
              <button
                key={example}
                type="button"
                onClick={() => handleExampleClick(example)}
                title={`Search for "${example}"`}
                className={`rounded-full px-2.5 py-0.5 text-xs transition-colors ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/50'
                    : 'bg-slate-800/80 text-slate-300 hover:bg-slate-800 hover:text-slate-100'
                }`}
              >
                {example}
              </button>
            )
          })}
        </div>

        {/* Collapsible Filters Section (Date, Cloud, Tile Span & Area of Interest) */}
        <div className="rounded-lg bg-slate-950/60 ring-1 ring-slate-800/80">
          <button
            type="button"
            onClick={() => setFiltersOpen((prev) => !prev)}
            aria-expanded={filtersOpen}
            className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-xs font-medium text-slate-300 transition-colors hover:text-slate-100"
          >
            <span className="inline-flex min-w-0 items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 shrink-0 text-slate-400" />
              <span>Filters</span>
              {activeFilterCount > 0 ? (
                <span className="rounded-full bg-cyan-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-300">
                  {activeFilterCount} active
                </span>
              ) : (
                <span className="truncate text-[10px] font-normal text-slate-500">
                  {filters.tileSpanKm.toFixed(1)}km • ≤{filters.maxCloudCover}% cloud
                </span>
              )}
            </span>
            {filtersOpen ? (
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
            )}
          </button>

          {filtersOpen && (
            <div className="space-y-3 border-t border-slate-800/80 p-3">
              <div className="grid grid-cols-2 gap-2">
                <label className="block">
                  <span className="mb-1 flex items-center gap-1 text-[11px] font-medium text-slate-400">
                    <Calendar className="h-3 w-3" />
                    From date
                  </span>
                  <input
                    type="date"
                    value={filters.startDate}
                    onChange={(e) => handleDateChange('startDate', e.target.value)}
                    className="w-full rounded-md border border-slate-700/80 bg-slate-900 px-2 py-1.5 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
                  />
                </label>
                <label className="block">
                  <span className="mb-1 flex items-center gap-1 text-[11px] font-medium text-slate-400">
                    <Calendar className="h-3 w-3" />
                    To date
                  </span>
                  <input
                    type="date"
                    value={filters.endDate}
                    onChange={(e) => handleDateChange('endDate', e.target.value)}
                    className="w-full rounded-md border border-slate-700/80 bg-slate-900 px-2 py-1.5 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
                  />
                </label>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[11px] text-slate-500">Quick dates:</span>
                {[
                  { label: '2024', from: '2024-01-01', to: '2024-12-31' },
                  { label: '2023–24', from: '2023-01-01', to: '2024-12-31' },
                  { label: 'All', from: '', to: '' },
                ].map((preset) => {
                  const active = filters.startDate === preset.from && filters.endDate === preset.to
                  return (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => handleDatePreset(preset.from, preset.to)}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                        active
                          ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                          : 'bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                      }`}
                    >
                      {preset.label}
                    </button>
                  )
                })}
              </div>

              <div className="flex items-center justify-between gap-2 rounded-md bg-slate-900/70 px-2.5 py-2">
                <span className="flex items-center gap-1.5 text-xs text-slate-300">
                  <Cloud className="h-3.5 w-3.5 text-slate-400" />
                  Max cloud
                </span>
                <div className="flex items-center gap-1">
                  {[
                    { label: '10%', value: 10 },
                    { label: '25%', value: 25 },
                    { label: '50%', value: 50 },
                    { label: 'Any', value: 100 },
                  ].map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => handleCloudChange(opt.value)}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                        filters.maxCloudCover === opt.value
                          ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                          : 'bg-slate-950 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-2 rounded-md bg-slate-900/70 p-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="flex items-center gap-1.5 text-xs text-slate-300"
                    title="Square ground coverage per tile at native 10 m/px Sentinel-2 scale"
                  >
                    <Maximize2 className="h-3.5 w-3.5 text-cyan-400" />
                    Tile range
                  </span>
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono text-[11px] font-medium text-slate-200">
                      {filters.tileSpanKm.toFixed(1)} km
                    </span>
                    <span className="text-[10px] text-slate-500">
                      ({tilePx}px)
                    </span>
                    {isRecommendedSpan ? (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
                        Rec.
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => handleTileSpanPreset(RECOMMENDED_TILE_SPAN_KM)}
                        title="Reset to recommended 2.5 km (256×256 px @ 10 m/px)"
                        className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-cyan-300 transition-colors hover:bg-slate-700"
                      >
                        Reset 2.5
                      </button>
                    )}
                  </div>
                </div>

                <input
                  type="range"
                  min={MIN_TILE_SPAN_KM}
                  max={MAX_TILE_SPAN_KM}
                  step={0.5}
                  value={filters.tileSpanKm}
                  onChange={(e) => handleTileSpanSlider(Number(e.target.value))}
                  onMouseUp={() => {
                    if (filters.query.trim()) onSearch()
                  }}
                  onTouchEnd={() => {
                    if (filters.query.trim()) onSearch()
                  }}
                  aria-label="Tile coverage range in kilometers"
                  className="w-full accent-cyan-400"
                />

                <div className="flex items-center justify-between gap-1 text-[10px] text-slate-500">
                  <span>Min {MIN_TILE_SPAN_KM} km</span>
                  <span>
                    Rec. {RECOMMENDED_TILE_SPAN_KM} km • Zoom {recZoom.target}
                  </span>
                  <span>Max {MAX_TILE_SPAN_KM} km</span>
                </div>

                <div className="grid grid-cols-4 gap-1">
                  {TILE_SPAN_PRESETS_KM.map((presetKm) => {
                    const active = Math.abs(filters.tileSpanKm - presetKm) < 0.05
                    const isRec = presetKm === RECOMMENDED_TILE_SPAN_KM
                    return (
                      <button
                        key={presetKm}
                        type="button"
                        onClick={() => handleTileSpanPreset(presetKm)}
                        title={
                          isRec
                            ? 'Recommended: 2.5 km (256×256 native 10 m/px)'
                            : `Set tile coverage to ${presetKm} km (${estimateTilePixels(presetKm)}×${estimateTilePixels(presetKm)} px)`
                        }
                        className={`rounded px-1.5 py-1 text-[11px] font-medium transition-colors ${
                          active
                            ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                            : 'bg-slate-950 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                        }`}
                      >
                        {presetKm} km{isRec ? ' ★' : ''}
                      </button>
                    )
                  })}
                </div>
              </div>

              <div className="space-y-1.5 rounded-md bg-slate-900/70 p-2.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    className="flex cursor-pointer items-center gap-2 text-xs text-slate-200"
                    title="Only show satellite scenes inside the selected geographic area"
                  >
                    <input
                      type="checkbox"
                      checked={filters.aoiEnabled}
                      onChange={handleAoiToggle}
                      className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-950 accent-cyan-400"
                    />
                    <span>Area of interest</span>
                  </label>
                  <button
                    type="button"
                    disabled={!canCaptureMapAoi}
                    onClick={onCaptureMapAoi}
                    title="Use the area currently visible on the map as the search filter"
                    className="inline-flex items-center gap-1 rounded-md bg-slate-800 px-2 py-1 text-[11px] font-medium text-slate-200 transition-colors hover:bg-slate-700 hover:text-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Crosshair className="h-3 w-3" />
                    Use map view
                  </button>
                </div>
                <p className="text-[11px] text-slate-400">
                  {filters.aoiEnabled
                    ? `Filtered to ${formatAoiLabel(filters.aoiBbox)}`
                    : 'Searching all regions'}
                </p>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 2. Before & After Comparison Selection */}
      <div className="shrink-0 space-y-2 border-b border-slate-800/70 bg-slate-950/35 px-3 py-2.5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-slate-200">Dates to Compare</span>
          <button
            type="button"
            disabled={!t1Scene || !t2Scene}
            onClick={onSwapPair}
            title="Swap Before and After scenes"
            className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs text-slate-400 transition-colors hover:bg-slate-800 hover:text-cyan-300 disabled:opacity-40"
          >
            <ArrowLeftRight className="h-3 w-3" />
            Swap
          </button>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-lg bg-amber-500/8 px-2.5 py-2 ring-1 ring-amber-500/25">
            <div className="text-[10px] font-semibold tracking-wide text-amber-300 uppercase">
              Before
            </div>
            <div className="mt-0.5 truncate text-xs font-medium text-slate-100">
              {t1Scene ? t1Scene.acquisitionDate : 'Not chosen'}
            </div>
            <div className="truncate text-[11px] text-slate-400" title={t1Scene?.id}>
              {t1Scene ? t1Scene.locationName : 'Pick from results'}
            </div>
          </div>

          <div className="rounded-lg bg-cyan-500/8 px-2.5 py-2 ring-1 ring-cyan-500/25">
            <div className="text-[10px] font-semibold tracking-wide text-cyan-300 uppercase">
              After
            </div>
            <div className="mt-0.5 truncate text-xs font-medium text-slate-100">
              {t2Scene ? t2Scene.acquisitionDate : 'Not chosen'}
            </div>
            <div className="truncate text-[11px] text-slate-400" title={t2Scene?.id}>
              {t2Scene ? t2Scene.locationName : 'Pick from results'}
            </div>
          </div>
        </div>

        {sameSceneSelected && (
          <p className="text-xs text-amber-300">
            Choose two different dates for Before and After to detect changes.
          </p>
        )}

        <button
          type="button"
          disabled={!t1Scene || !t2Scene || sameSceneSelected || comparisonLoading}
          onClick={onRunComparison}
          title="Detect changes between the selected Before and After scenes"
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-500/20 px-3 py-2 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40 transition-colors hover:bg-emerald-500/30 disabled:cursor-not-allowed disabled:opacity-45"
        >
          {comparisonLoading ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Play className="h-3.5 w-3.5" />
          )}
          {comparisonLoading ? 'Analyzing Changes...' : 'Compare Dates'}
        </button>
      </div>

      {/* 3. Search Results */}
      <div className="flex shrink-0 items-center justify-between px-3 pt-2 pb-1 text-xs text-slate-400">
        <span className="font-medium text-slate-300">
          {loading
            ? 'Searching imagery...'
            : `${results.length} Scene${results.length === 1 ? '' : 's'} Found`}
        </span>
      </div>

      <div className="min-h-0 flex-1 space-y-2 overflow-x-hidden overflow-y-auto px-3 pt-1 pb-3">
        {error && (
          <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-200 ring-1 ring-rose-500/30">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <div className="space-y-2">
                <p className="leading-relaxed">{error}</p>
                <button
                  type="button"
                  onClick={() => onSearch()}
                  className="rounded-md bg-rose-500/20 px-2.5 py-1 text-xs font-medium text-rose-200 transition-colors hover:bg-rose-500/30"
                >
                  Retry search
                </button>
              </div>
            </div>
          </div>
        )}

        {!loading && !error && results.length === 0 && (
          <div className="rounded-lg border border-dashed border-slate-800 bg-slate-950/40 p-5 text-center">
            <Search className="mx-auto mb-2 h-5 w-5 text-slate-600" />
            <p className="text-xs font-medium text-slate-200">No matching scenes found</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-400">
              Try a broader description, widen your date range, or turn off the area filter.
            </p>
            {hasAnySearchOrFilter && (
              <button
                type="button"
                onClick={onResetFilters}
                className="mt-3 rounded-md bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-slate-700 hover:text-cyan-300"
              >
                Reset search &amp; filters
              </button>
            )}
          </div>
        )}

        {results.map((scene) => {
          const isSelected = scene.id === selectedSceneId
          const isT1 = t1Scene?.id === scene.id
          const isT2 = t2Scene?.id === scene.id
          const primaryTitle =
            scene.locationName && scene.locationName !== scene.id
              ? scene.locationName
              : scene.id

          return (
            <div
              key={scene.id}
              role="button"
              tabIndex={0}
              onClick={() => onSelectScene(scene)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  onSelectScene(scene)
                }
              }}
              className={`cursor-pointer rounded-lg p-3 transition-all focus:ring-2 focus:ring-cyan-400/70 focus:outline-none ${
                isSelected
                  ? 'bg-slate-800/85 ring-1 ring-cyan-400/70'
                  : 'bg-slate-950/70 ring-1 ring-slate-800/80 hover:bg-slate-900 hover:ring-slate-700'
              }`}
            >
              <div className="flex gap-3">
                <SceneThumbnail url={scene.thumbnailUrl} alt={primaryTitle} />

                <div className="min-w-0 flex-1">
                  <div className="flex items-start justify-between gap-2">
                    <div className="truncate text-xs font-semibold text-slate-100" title={scene.id}>
                      {primaryTitle}
                    </div>
                    <span
                      className="shrink-0 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-300"
                      title="Semantic match similarity score"
                    >
                      {Math.round(scene.similarityScore * 100)}% match
                    </span>
                  </div>

                  <div className="mt-0.5 truncate font-mono text-[11px] text-slate-400" title={scene.id}>
                    {scene.id}
                  </div>

                  <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-300">
                    <span className="inline-flex items-center gap-1" title="Acquisition date">
                      <Calendar className="h-3 w-3 text-slate-500" />
                      {scene.acquisitionDate}
                    </span>
                    <span className="inline-flex items-center gap-1" title="Cloud cover percentage">
                      <Cloud className="h-3 w-3 text-slate-500" />
                      {scene.cloudCoverPct !== null
                        ? `${scene.cloudCoverPct.toFixed(0)}% cloud`
                        : 'Cloud N/A'}
                    </span>
                  </div>

                  <div
                    className="mt-1 flex items-center gap-1 truncate text-[11px] text-slate-500"
                    title={`Bounds: ${formatBboxDetailed(scene.bbox)}`}
                  >
                    <MapPin className="h-3 w-3 shrink-0 text-slate-600" />
                    <span className="truncate">{formatBboxShort(scene.bbox)}</span>
                  </div>
                </div>
              </div>

              {/* Role Assignment Actions */}
              <div className="mt-2.5 flex items-center justify-between border-t border-slate-800/70 pt-2">
                <span className="text-[11px] text-slate-500">
                  {scene.sensor}
                  {isSelected ? ' • Viewing on map' : ''}
                </span>

                <div className="flex items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    onClick={() => onAssignT1(scene)}
                    title="Use this scene as the Before (earlier) image"
                    className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors ${
                      isT1
                        ? 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-400/70'
                        : 'bg-slate-900 text-slate-400 ring-1 ring-slate-700/80 hover:text-amber-300'
                    }`}
                  >
                    {isT1 ? '✓ Before' : 'Before'}
                  </button>
                  <button
                    type="button"
                    onClick={() => onAssignT2(scene)}
                    title="Use this scene as the After (later) image"
                    className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors ${
                      isT2
                        ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-400/70'
                        : 'bg-slate-900 text-slate-400 ring-1 ring-slate-700/80 hover:text-cyan-300'
                    }`}
                  >
                    {isT2 ? '✓ After' : 'After'}
                  </button>
                </div>
              </div>
            </div>
          )
        })}
      </div>
    </aside>
  )
}
