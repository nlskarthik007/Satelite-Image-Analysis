import { useMemo, useState } from 'react'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Crosshair,
  ImageOff,
  Loader2,
  Ruler,
  ScanSearch,
  SlidersHorizontal,
} from 'lucide-react'
import type { ChangeFeature, ComparisonAnalysis } from '../types'
import { formatAreaSqM } from '../utils/geo'

interface InspectorPanelProps {
  comparison: ComparisonAnalysis | null
  loading: boolean
  error: string | null
  confidenceThreshold: number
  selectedRegionId: string | null
  onThresholdChange: (nextThreshold: number) => void
  onSelectRegion: (regionId: string | null) => void
}

function PreviewCard({
  label,
  url,
  accentClass,
}: {
  label: string
  url: string | null
  accentClass: string
}) {
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const failed = Boolean(url && failedUrl === url)

  return (
    <div className="overflow-hidden rounded border border-slate-800 bg-slate-950">
      <div className={`border-b border-slate-800/80 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase ${accentClass}`}>
        {label}
      </div>
      {url && !failed ? (
        <img
          src={url}
          alt={`${label} preview`}
          onError={() => setFailedUrl(url)}
          className="aspect-[4/3] w-full bg-slate-950 object-cover"
        />
      ) : (
        <div className="flex aspect-[4/3] w-full flex-col items-center justify-center gap-1 bg-slate-950 text-slate-600">
          <ImageOff className="h-3.5 w-3.5" />
          <span className="text-[9px]">Unavailable</span>
        </div>
      )}
    </div>
  )
}

export function InspectorPanel({
  comparison,
  loading,
  error,
  confidenceThreshold,
  selectedRegionId,
  onThresholdChange,
  onSelectRegion,
}: InspectorPanelProps) {
  const allFeatures = useMemo<ChangeFeature[]>(
    () => comparison?.geojson?.features ?? [],
    [comparison],
  )

  const passingFeatures = useMemo<ChangeFeature[]>(
    () =>
      allFeatures.filter((f) => {
        const c = f.properties.confidence
        return c === null || c >= confidenceThreshold
      }),
    [allFeatures, confidenceThreshold],
  )

  const selectedFeature = useMemo<ChangeFeature | null>(() => {
    if (!selectedRegionId) return null
    return allFeatures.find((f) => f.properties.regionId === selectedRegionId) ?? null
  }, [allFeatures, selectedRegionId])

  // Compute threshold-aware area and confidence when features carry per-region metrics,
  // falling back to comparison-level metrics without inventing values.
  const displayedAreaSqM = useMemo<number | null>(() => {
    if (!comparison) return null
    const featureAreas = passingFeatures
      .map((f) => f.properties.areaSqM)
      .filter((a): a is number => a !== null)
    if (allFeatures.length > 0 && featureAreas.length === passingFeatures.length) {
      return featureAreas.reduce((sum, a) => sum + a, 0)
    }
    return comparison.changedAreaSqM
  }, [comparison, allFeatures.length, passingFeatures])

  const displayedConfidence = useMemo<number | null>(() => {
    if (!comparison) return null
    const featureConfs = passingFeatures
      .map((f) => f.properties.confidence)
      .filter((c): c is number => c !== null)
    if (passingFeatures.length > 0 && featureConfs.length > 0) {
      return Number((featureConfs.reduce((s, c) => s + c, 0) / featureConfs.length).toFixed(2))
    }
    return comparison.confidenceScore
  }, [comparison, passingFeatures])

  return (
    <aside className="flex w-full shrink-0 flex-col border-t border-slate-800/90 bg-slate-900/75 lg:h-full lg:w-[312px] lg:border-t-0 lg:border-l">
      {/* Panel Header */}
      <div className="flex items-center justify-between border-b border-slate-800/90 px-3.5 py-2.5">
        <div className="flex items-center gap-2 text-xs font-semibold tracking-wider text-slate-200 uppercase">
          <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
          <h2>Change Inspector</h2>
        </div>
        {comparison?.isMock && (
          <span className="rounded border border-slate-700 bg-slate-800/80 px-1.5 py-0.5 font-mono text-[9px] text-slate-300">
            MOCK DATA
          </span>
        )}
      </div>

      {/* Scrollable Inspector Content */}
      <div className="min-h-0 flex-1 space-y-3.5 overflow-y-auto p-3.5">
        {loading && (
          <div className="flex items-center gap-2 rounded border border-cyan-500/30 bg-cyan-500/10 px-3 py-2 text-xs text-cyan-200">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
            <span>Running change detection analysis...</span>
          </div>
        )}

        {error && (
          <div className="rounded border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-200">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          </div>
        )}

        {/* Summary Metrics Grid */}
        <section>
          <div className="mb-2 flex items-center justify-between">
            <span className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
              Analysis Metrics
            </span>
            {comparison?.crsMatch !== null && comparison?.crsMatch !== undefined && (
              <span
                className={`inline-flex items-center gap-1 font-mono text-[10px] ${
                  comparison.crsMatch ? 'text-emerald-400' : 'text-amber-400'
                }`}
              >
                <CheckCircle2 className="h-3 w-3" />
                {comparison.crsMatch ? 'CRS Match' : 'CRS Mismatch'}
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 gap-2">
            <div className="flex items-center justify-between rounded border border-slate-800 bg-slate-950/80 px-2.5 py-2">
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <Ruler className="h-3.5 w-3.5 text-cyan-400" />
                <span>Changed Area</span>
              </div>
              <span className="font-mono text-xs font-semibold text-slate-100">
                {comparison ? formatAreaSqM(displayedAreaSqM) : '—'}
              </span>
            </div>

            <div className="flex items-center justify-between rounded border border-slate-800 bg-slate-950/80 px-2.5 py-2">
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <Crosshair className="h-3.5 w-3.5 text-amber-400" />
                <span>Registration Error</span>
              </div>
              <span className="font-mono text-xs font-semibold text-slate-100">
                {comparison?.registrationErrorPx !== null &&
                comparison?.registrationErrorPx !== undefined
                  ? `${comparison.registrationErrorPx.toFixed(2)} px`
                  : 'Unavailable'}
              </span>
            </div>

            <div className="flex items-center justify-between rounded border border-slate-800 bg-slate-950/80 px-2.5 py-2">
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <Activity className="h-3.5 w-3.5 text-emerald-400" />
                <span>Confidence Score</span>
              </div>
              <span className="font-mono text-xs font-semibold text-slate-100">
                {displayedConfidence !== null
                  ? `${displayedConfidence.toFixed(2)} (${Math.round(displayedConfidence * 100)}%)`
                  : 'Unavailable'}
              </span>
            </div>
          </div>
        </section>

        {/* Adjustable Confidence Threshold */}
        <section className="rounded border border-slate-800 bg-slate-950/70 p-2.5">
          <div className="flex items-center justify-between text-xs">
            <label
              htmlFor="confidence-threshold-slider"
              className="text-[11px] font-medium text-slate-300"
            >
              Confidence Threshold
            </label>
            <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-300">
              {confidenceThreshold.toFixed(2)}
            </span>
          </div>
          <input
            id="confidence-threshold-slider"
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={confidenceThreshold}
            onChange={(e) => onThresholdChange(Number(e.target.value))}
            className="mt-2 w-full accent-cyan-400"
          />
          <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-slate-500">
            <span>0.00 (All)</span>
            <span>
              {passingFeatures.length} / {allFeatures.length} regions pass
            </span>
            <span>1.00</span>
          </div>
        </section>

        {/* Region Inspector */}
        <section className="border-t border-slate-800/80 pt-3">
          <div className="mb-2 flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
              <ScanSearch className="h-3.5 w-3.5 text-amber-400" />
              <span>Region Inspector</span>
            </div>
            {selectedFeature && (
              <button
                type="button"
                onClick={() => onSelectRegion(null)}
                className="text-[10px] text-slate-400 hover:text-slate-200"
              >
                Clear
              </button>
            )}
          </div>

          {!selectedFeature ? (
            <div className="rounded border border-dashed border-slate-800 bg-slate-950/50 p-3 text-center text-[11px] text-slate-500">
              Click a change polygon on the map or choose a region below to inspect its classification and imagery chips.
            </div>
          ) : (
            <div className="space-y-2.5 rounded border border-amber-500/35 bg-slate-950/90 p-2.5">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <div>
                  <div className="text-[9px] tracking-wider text-slate-500 uppercase">Region ID</div>
                  <div className="font-mono text-xs font-semibold text-amber-300">
                    {selectedFeature.properties.regionId}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-[9px] tracking-wider text-slate-500 uppercase">Confidence</div>
                  <div className="font-mono text-xs font-semibold text-slate-100">
                    {selectedFeature.properties.confidence !== null
                      ? `${Math.round(selectedFeature.properties.confidence * 100)}%`
                      : 'Unavailable'}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <div>
                  <div className="text-[9px] tracking-wider text-slate-500 uppercase">
                    Classification
                  </div>
                  <div className="mt-0.5 text-slate-200">
                    {selectedFeature.properties.classification ?? 'Unclassified'}
                  </div>
                </div>
                <div>
                  <div className="text-[9px] tracking-wider text-slate-500 uppercase">
                    Region Area
                  </div>
                  <div className="mt-0.5 font-mono text-slate-200">
                    {formatAreaSqM(selectedFeature.properties.areaSqM)}
                  </div>
                </div>
              </div>

              {selectedFeature.properties.notes && (
                <p className="rounded bg-slate-900/90 px-2 py-1.5 text-[11px] leading-relaxed text-slate-400">
                  {selectedFeature.properties.notes}
                </p>
              )}

              {/* Before / After / Change Mask Previews */}
              <div>
                <div className="mb-1.5 text-[9px] font-semibold tracking-wider text-slate-500 uppercase">
                  Imagery &amp; Mask Chips
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  <PreviewCard
                    label="Before"
                    url={selectedFeature.properties.beforePreviewUrl ?? comparison?.t1ImageUrl ?? null}
                    accentClass="text-amber-300"
                  />
                  <PreviewCard
                    label="After"
                    url={selectedFeature.properties.afterPreviewUrl ?? comparison?.t2ImageUrl ?? null}
                    accentClass="text-cyan-300"
                  />
                  <PreviewCard
                    label="Mask"
                    url={selectedFeature.properties.maskPreviewUrl ?? comparison?.maskOverlayUrl ?? null}
                    accentClass="text-emerald-300"
                  />
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Passing Regions List for quick keyboard/mouse selection */}
        {allFeatures.length > 0 && (
          <section className="border-t border-slate-800/80 pt-3">
            <div className="mb-1.5 flex items-center justify-between text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
              <span>Detected Regions ({passingFeatures.length})</span>
              {allFeatures.length > passingFeatures.length && (
                <span className="font-normal text-slate-500 normal-case">
                  {allFeatures.length - passingFeatures.length} filtered
                </span>
              )}
            </div>

            {passingFeatures.length === 0 ? (
              <div className="rounded border border-slate-800 bg-slate-950/60 p-2.5 text-[11px] text-slate-500">
                No polygons meet the {confidenceThreshold.toFixed(2)} confidence threshold. Lower the threshold to inspect detections.
              </div>
            ) : (
              <div className="space-y-1">
                {passingFeatures.map((f) => {
                  const id = f.properties.regionId
                  const active = id === selectedRegionId
                  const conf = f.properties.confidence
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => onSelectRegion(id)}
                      className={`flex w-full items-center justify-between rounded border px-2 py-1.5 text-left transition-colors ${
                        active
                          ? 'border-amber-500/60 bg-amber-500/10 text-amber-200'
                          : 'border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-700 hover:bg-slate-900'
                      }`}
                    >
                      <div className="min-w-0 pr-2">
                        <div className="truncate font-mono text-[11px] font-medium">{id}</div>
                        <div className="truncate text-[10px] text-slate-400">
                          {f.properties.classification ?? 'Unclassified'}
                        </div>
                      </div>
                      <span className="shrink-0 font-mono text-[10px] text-cyan-300">
                        {conf !== null ? `${Math.round(conf * 100)}%` : '—'}
                      </span>
                    </button>
                  )
                })}
              </div>
            )}
          </section>
        )}
      </div>
    </aside>
  )
}
