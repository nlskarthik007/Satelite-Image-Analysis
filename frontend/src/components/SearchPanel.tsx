import { useState, type FormEvent } from 'react'
import {
  AlertCircle,
  ArrowLeftRight,
  Calendar,
  Cloud,
  Crosshair,
  ImageOff,
  Loader2,
  MapPin,
  Play,
  RotateCcw,
  Search,
  Sparkles,
} from 'lucide-react'
import { EXAMPLE_SEARCH_QUERIES } from '../data/mockData'
import type { BoundingBox, SatelliteScene, SearchFilters } from '../types'
import { formatBboxDetailed, formatBboxShort } from '../utils/geo'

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
      <div className="flex h-16 w-20 shrink-0 items-center justify-center rounded border border-slate-800 bg-slate-950 text-slate-600">
        <ImageOff className="h-4 w-4" />
      </div>
    )
  }

  return (
    <img
      src={url}
      alt={alt}
      onError={() => setFailedUrl(url)}
      className="h-16 w-20 shrink-0 rounded border border-slate-700/80 bg-slate-950 object-cover"
    />
  )
}

function formatAoiLabel(bbox: BoundingBox): string {
  return `${bbox[1].toFixed(2)}°..${bbox[3].toFixed(2)}°N, ${bbox[0].toFixed(2)}°..${bbox[2].toFixed(2)}°E`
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

  const handleAoiToggle = () => {
    const next = { ...filters, aoiEnabled: !filters.aoiEnabled }
    onFiltersChange(next)
    onSearch(next)
  }

  const sameSceneSelected = Boolean(t1Scene && t2Scene && t1Scene.id === t2Scene.id)

  return (
    <aside className="flex w-full shrink-0 flex-col border-b border-slate-800/90 bg-slate-900/75 lg:h-full lg:w-[336px] lg:border-r lg:border-b-0">
      {/* Header & Search Form */}
      <div className="border-b border-slate-800/90 p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs font-semibold tracking-wider text-slate-200 uppercase">
            <Search className="h-3.5 w-3.5 text-cyan-400" />
            <h2>Scene Search</h2>
          </div>
          <button
            type="button"
            onClick={onResetFilters}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-slate-400 transition-colors hover:bg-slate-800 hover:text-slate-200"
            title="Reset search query and filters"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>
        </div>

        <form onSubmit={handleSubmit} className="flex gap-1.5">
          <input
            type="text"
            value={filters.query}
            onChange={(e) => onFiltersChange({ ...filters, query: e.target.value })}
            placeholder="Describe land cover or change..."
            aria-label="Natural-language satellite scene search"
            className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex shrink-0 items-center gap-1.5 rounded border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-300 transition-colors hover:bg-cyan-500/25 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
            Search
          </button>
        </form>

        {/* Example Query Chips */}
        <div className="mt-2.5">
          <div className="mb-1 flex items-center gap-1 text-[10px] font-medium tracking-wide text-slate-400 uppercase">
            <Sparkles className="h-3 w-3 text-slate-500" />
            <span>Examples</span>
          </div>
          <div className="flex flex-wrap gap-1">
            {EXAMPLE_SEARCH_QUERIES.map((example) => {
              const active = filters.query.trim().toLowerCase() === example.toLowerCase()
              return (
                <button
                  key={example}
                  type="button"
                  onClick={() => handleExampleClick(example)}
                  className={`rounded border px-2 py-0.5 text-[11px] transition-colors ${
                    active
                      ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                      : 'border-slate-700/80 bg-slate-950/70 text-slate-300 hover:border-slate-600 hover:text-slate-100'
                  }`}
                >
                  {example}
                </button>
              )
            })}
          </div>
        </div>

        {/* Temporal & AOI Filters */}
        <div className="mt-3 grid grid-cols-2 gap-2">
          <label className="block">
            <span className="mb-1 flex items-center gap-1 text-[10px] font-medium text-slate-400 uppercase">
              <Calendar className="h-3 w-3" />
              Start Date
            </span>
            <input
              type="date"
              value={filters.startDate}
              onChange={(e) => handleDateChange('startDate', e.target.value)}
              className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 focus:border-cyan-500 focus:outline-none"
            />
          </label>
          <label className="block">
            <span className="mb-1 flex items-center gap-1 text-[10px] font-medium text-slate-400 uppercase">
              <Calendar className="h-3 w-3" />
              End Date
            </span>
            <input
              type="date"
              value={filters.endDate}
              onChange={(e) => handleDateChange('endDate', e.target.value)}
              className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 focus:border-cyan-500 focus:outline-none"
            />
          </label>
        </div>

        {/* AOI Bounding-Box Filter */}
        <div className="mt-2.5 rounded border border-slate-800 bg-slate-950/70 p-2">
          <div className="flex items-center justify-between gap-2">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
              <input
                type="checkbox"
                checked={filters.aoiEnabled}
                onChange={handleAoiToggle}
                className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 accent-cyan-500"
              />
              <span className="font-medium">AOI Bounding Box</span>
            </label>
            <button
              type="button"
              disabled={!canCaptureMapAoi}
              onClick={onCaptureMapAoi}
              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[10px] text-slate-300 transition-colors hover:border-cyan-500/50 hover:text-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
              title="Set AOI filter to current map viewport bounds"
            >
              <Crosshair className="h-2.5 w-2.5" />
              Use Map View
            </button>
          </div>
          <div className="mt-1 font-mono text-[10px] text-slate-400">
            {filters.aoiEnabled ? formatAoiLabel(filters.aoiBbox) : 'Global search (AOI filter disabled)'}
          </div>
        </div>
      </div>

      {/* Active Bi-Temporal Pair Bar */}
      <div className="border-b border-slate-800/90 bg-slate-950/60 px-3.5 py-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
            Bi-Temporal Pair
          </span>
          <button
            type="button"
            disabled={!t1Scene || !t2Scene}
            onClick={onSwapPair}
            className="inline-flex items-center gap-1 text-[10px] text-slate-400 hover:text-cyan-300 disabled:opacity-40"
            title="Swap Before (T1) and After (T2)"
          >
            <ArrowLeftRight className="h-3 w-3" />
            Swap T1/T2
          </button>
        </div>

        <div className="grid grid-cols-2 gap-1.5 text-[11px]">
          <div className="rounded border border-amber-500/30 bg-amber-500/5 px-2 py-1">
            <div className="text-[9px] font-semibold tracking-wider text-amber-400 uppercase">
              Before (T1)
            </div>
            <div className="truncate font-mono text-[11px] text-slate-200">
              {t1Scene ? t1Scene.acquisitionDate : 'Not set'}
            </div>
            <div className="truncate text-[10px] text-slate-400">
              {t1Scene ? t1Scene.id : 'Select a scene'}
            </div>
          </div>

          <div className="rounded border border-cyan-500/30 bg-cyan-500/5 px-2 py-1">
            <div className="text-[9px] font-semibold tracking-wider text-cyan-400 uppercase">
              After (T2)
            </div>
            <div className="truncate font-mono text-[11px] text-slate-200">
              {t2Scene ? t2Scene.acquisitionDate : 'Not set'}
            </div>
            <div className="truncate text-[10px] text-slate-400">
              {t2Scene ? t2Scene.id : 'Select a scene'}
            </div>
          </div>
        </div>

        {sameSceneSelected && (
          <p className="mt-1.5 text-[10px] text-amber-400">
            Select two different acquisition dates for Before and After comparison.
          </p>
        )}

        <button
          type="button"
          disabled={!t1Scene || !t2Scene || sameSceneSelected || comparisonLoading}
          onClick={onRunComparison}
          className="mt-2 flex w-full items-center justify-center gap-1.5 rounded border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-300 transition-colors hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-45"
        >
          {comparisonLoading ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Play className="h-3.5 w-3.5" />
          )}
          Run Change Comparison
        </button>
      </div>

      {/* Results Header */}
      <div className="flex items-center justify-between border-b border-slate-800/70 px-3.5 py-2 text-[11px] text-slate-400">
        <span>
          {loading ? 'Searching index...' : `${results.length} matching scene${results.length === 1 ? '' : 's'}`}
        </span>
        {results.some((r) => r.isMock) && (
          <span className="rounded border border-slate-700 bg-slate-800/80 px-1.5 py-0.5 font-mono text-[9px] text-slate-300">
            MOCK INDEX
          </span>
        )}
      </div>

      {/* Scrollable Results List */}
      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-3">
        {error && (
          <div className="rounded border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-200">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          </div>
        )}

        {!loading && !error && results.length === 0 && (
          <div className="rounded border border-dashed border-slate-800 bg-slate-950/40 p-4 text-center">
            <p className="text-xs font-medium text-slate-300">No matching satellite scenes</p>
            <p className="mt-1 text-[11px] text-slate-500">
              Try broadening the date range, disabling the AOI filter, or choosing an example query.
            </p>
            <button
              type="button"
              onClick={onResetFilters}
              className="mt-3 rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-200 hover:border-cyan-500/50 hover:text-cyan-300"
            >
              Reset all filters
            </button>
          </div>
        )}

        {results.map((scene) => {
          const isSelected = scene.id === selectedSceneId
          const isT1 = t1Scene?.id === scene.id
          const isT2 = t2Scene?.id === scene.id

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
              className={`group cursor-pointer rounded-md border p-2.5 transition-colors focus:ring-1 focus:ring-cyan-500 focus:outline-none ${
                isSelected
                  ? 'border-cyan-500/70 bg-slate-800/80'
                  : 'border-slate-800 bg-slate-950/75 hover:border-slate-700 hover:bg-slate-900'
              }`}
            >
              <div className="flex gap-2.5">
                <SceneThumbnail url={scene.thumbnailUrl} alt={scene.id} />

                <div className="min-w-0 flex-1">
                  <div className="flex items-start justify-between gap-1.5">
                    <div className="truncate font-mono text-[11px] font-semibold text-slate-100" title={scene.id}>
                      {scene.id}
                    </div>
                    <span className="shrink-0 rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-300">
                      {Math.round(scene.similarityScore * 100)}%
                    </span>
                  </div>

                  <div className="mt-0.5 truncate text-[11px] text-slate-300">{scene.locationName}</div>

                  <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-slate-400">
                    <span className="inline-flex items-center gap-1 font-mono text-slate-300">
                      <Calendar className="h-3 w-3 text-slate-500" />
                      {scene.acquisitionDate}
                    </span>
                    <span className="inline-flex items-center gap-1 font-mono">
                      <Cloud className="h-3 w-3 text-slate-500" />
                      {scene.cloudCoverPct !== null ? `${scene.cloudCoverPct.toFixed(1)}%` : 'N/A'}
                    </span>
                  </div>

                  <div
                    className="mt-1 flex items-center gap-1 truncate font-mono text-[10px] text-slate-500"
                    title={formatBboxDetailed(scene.bbox)}
                  >
                    <MapPin className="h-3 w-3 shrink-0 text-slate-600" />
                    <span className="truncate">{formatBboxShort(scene.bbox)}</span>
                  </div>
                </div>
              </div>

              {/* Assignment & Selection Footer */}
              <div className="mt-2 flex items-center justify-between border-t border-slate-800/80 pt-2">
                <div className="flex items-center gap-1 text-[10px] text-slate-500">
                  <span>{scene.sensor}</span>
                  {isSelected && <span className="text-cyan-400">• Focused</span>}
                </div>

                <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    onClick={() => onAssignT1(scene)}
                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium transition-colors ${
                      isT1
                        ? 'border-amber-400 bg-amber-500/20 text-amber-300'
                        : 'border-slate-700 bg-slate-900 text-slate-400 hover:border-amber-500/50 hover:text-amber-300'
                    }`}
                  >
                    {isT1 ? 'T1 ✓' : 'Set T1'}
                  </button>
                  <button
                    type="button"
                    onClick={() => onAssignT2(scene)}
                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium transition-colors ${
                      isT2
                        ? 'border-cyan-400 bg-cyan-500/20 text-cyan-300'
                        : 'border-slate-700 bg-slate-900 text-slate-400 hover:border-cyan-500/50 hover:text-cyan-300'
                    }`}
                  >
                    {isT2 ? 'T2 ✓' : 'Set T2'}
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
