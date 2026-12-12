import { useMemo, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  HelpCircle,
  ImageOff,
  Loader2,
  MapPin,
  Printer,
  SlidersHorizontal,
} from 'lucide-react'
import type { ChangeCategory, ChangeFeature, ComparisonAnalysis, SatelliteScene } from '../types'
import { formatAreaSqM } from '../utils/geo'
import { printComparisonReport } from '../utils/reportPrint'

const CATEGORY_META: Record<
  ChangeCategory,
  {
    label: string
    shortLabel: string
    barClass: string
    dotClass: string
    badgeClass: string
  }
> = {
  infrastructure: {
    label: 'Infrastructure / Built-up',
    shortLabel: 'Infrastructure',
    barClass: 'bg-rose-500',
    dotClass: 'bg-rose-400',
    badgeClass: 'bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/35',
  },
  vegetation_loss: {
    label: 'Vegetation Loss',
    shortLabel: 'Veg Loss',
    barClass: 'bg-amber-500',
    dotClass: 'bg-amber-400',
    badgeClass: 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/35',
  },
  vegetation_gain: {
    label: 'Vegetation Growth',
    shortLabel: 'Veg Gain',
    barClass: 'bg-emerald-500',
    dotClass: 'bg-emerald-400',
    badgeClass: 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/35',
  },
  surface_change: {
    label: 'Other Surface Change',
    shortLabel: 'Surface',
    barClass: 'bg-sky-400',
    dotClass: 'bg-sky-400',
    badgeClass: 'bg-sky-500/15 text-sky-300 ring-1 ring-sky-500/35',
  },
}

function resolveFeatureCategory(feature: ChangeFeature): ChangeCategory {
  if (feature.properties.category) return feature.properties.category
  const cls = (feature.properties.classification ?? '').toLowerCase()
  if (cls.includes('infra') || cls.includes('built') || cls.includes('urban') || cls.includes('construction')) {
    return 'infrastructure'
  }
  if (cls.includes('vegetation loss') || cls.includes('clearing') || cls.includes('deforest')) {
    return 'vegetation_loss'
  }
  if (cls.includes('vegetation gain') || cls.includes('regrowth') || cls.includes('green')) {
    return 'vegetation_gain'
  }
  return 'surface_change'
}

interface InspectorPanelProps {
  comparison: ComparisonAnalysis | null
  t1Scene: SatelliteScene | null
  t2Scene: SatelliteScene | null
  loading: boolean
  error: string | null
  confidenceThreshold: number
  selectedRegionId: string | null
  onThresholdChange: (nextThreshold: number) => void
  onSelectRegion: (regionId: string | null) => void
  onRetryComparison?: () => void
}

function PreviewCard({
  label,
  sublabel,
  url,
  accentClass,
}: {
  label: string
  sublabel?: string | null
  url: string | null
  accentClass: string
}) {
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const failed = Boolean(url && failedUrl === url)

  return (
    <div className="overflow-hidden rounded-lg bg-slate-950 ring-1 ring-slate-800/80">
      <div className="flex items-center justify-between border-b border-slate-800/70 px-2 py-1">
        <span className={`text-[11px] font-semibold ${accentClass}`}>{label}</span>
        {sublabel && <span className="text-[10px] text-slate-500">{sublabel}</span>}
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
          <ImageOff className="h-4 w-4" />
          <span className="text-[10px]">No preview</span>
        </div>
      )}
    </div>
  )
}

function describeAlignmentQuality(
  regErrorPx: number | null | undefined,
  crsMatch: boolean | null | undefined,
): { label: string; detail: string; toneClass: string } {
  if (crsMatch === false) {
    return {
      label: 'Projection mismatch',
      detail: 'Coordinate systems differ between scenes',
      toneClass: 'text-amber-300',
    }
  }
  if (regErrorPx === null || regErrorPx === undefined) {
    return {
      label: 'Unavailable',
      detail: 'Alignment metrics not reported',
      toneClass: 'text-slate-400',
    }
  }
  if (regErrorPx <= 0.75) {
    return {
      label: 'High accuracy',
      detail: `${regErrorPx.toFixed(2)} px offset`,
      toneClass: 'text-emerald-300',
    }
  }
  if (regErrorPx <= 1.5) {
    return {
      label: 'Good alignment',
      detail: `${regErrorPx.toFixed(2)} px offset`,
      toneClass: 'text-cyan-300',
    }
  }
  return {
    label: 'Moderate offset',
    detail: `${regErrorPx.toFixed(2)} px offset`,
    toneClass: 'text-amber-300',
  }
}

export function InspectorPanel({
  comparison,
  t1Scene,
  t2Scene,
  loading,
  error,
  confidenceThreshold,
  selectedRegionId,
  onThresholdChange,
  onSelectRegion,
  onRetryComparison,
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

  const displayedTotalAreaSqM = useMemo<number | null>(() => {
    if (!comparison) return null
    const featureAreas = passingFeatures
      .map((f) => f.properties.areaSqM)
      .filter((a): a is number => a !== null)
    if (allFeatures.length > 0 && featureAreas.length === passingFeatures.length) {
      return featureAreas.reduce((sum, a) => sum + a, 0)
    }
    return comparison.changedAreaSqM
  }, [comparison, allFeatures.length, passingFeatures])

  const landCoverBreakdown = useMemo(() => {
    const totals: Record<ChangeCategory, { areaSqM: number; count: number }> = {
      infrastructure: { areaSqM: 0, count: 0 },
      vegetation_loss: { areaSqM: 0, count: 0 },
      vegetation_gain: { areaSqM: 0, count: 0 },
      surface_change: { areaSqM: 0, count: 0 },
    }
    let grandTotalSqM = 0
    for (const f of passingFeatures) {
      const cat = resolveFeatureCategory(f)
      const area = f.properties.areaSqM ?? 0
      totals[cat].areaSqM += area
      totals[cat].count += 1
      grandTotalSqM += area
    }
    const order: ChangeCategory[] = [
      'infrastructure',
      'vegetation_loss',
      'vegetation_gain',
      'surface_change',
    ]
    const items = order
      .map((key) => ({
        key,
        ...CATEGORY_META[key],
        areaSqM: totals[key].areaSqM,
        count: totals[key].count,
        pct: grandTotalSqM > 0 ? (totals[key].areaSqM / grandTotalSqM) * 100 : 0,
      }))
      .filter((item) => item.count > 0 || item.key !== 'surface_change')
    return { grandTotalSqM, items }
  }, [passingFeatures])

  const alignment = describeAlignmentQuality(
    comparison?.registrationErrorPx,
    comparison?.crsMatch,
  )

  const beforePreviewUrl =
    selectedFeature?.properties.beforePreviewUrl ??
    comparison?.t1ImageUrl ??
    t1Scene?.imageUrl ??
    null
  const afterPreviewUrl =
    selectedFeature?.properties.afterPreviewUrl ??
    comparison?.t2ImageUrl ??
    t2Scene?.imageUrl ??
    null
  const maskPreviewUrl =
    selectedFeature?.properties.maskPreviewUrl ?? comparison?.maskOverlayUrl ?? null

  const selectedConfPct =
    selectedFeature?.properties.confidence !== null &&
    selectedFeature?.properties.confidence !== undefined
      ? Math.round(selectedFeature.properties.confidence * 100)
      : null

  return (
    <aside className="flex max-h-[44vh] w-full shrink-0 flex-col overflow-x-hidden border-t border-slate-800/70 bg-slate-900/50 lg:h-full lg:max-h-none lg:w-[295px] lg:border-t-0 lg:border-l xl:w-[325px]">
      {/* Header */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800/70 px-3.5 py-2.5">
        <h2 className="text-xs font-semibold tracking-wide text-slate-100 uppercase">Change Inspector</h2>
        {comparison && (
          <button
            type="button"
            onClick={() =>
              printComparisonReport({
                comparison,
                t1Scene,
                t2Scene,
                confidenceThreshold,
              })
            }
            title="Print or save the change analysis report as a PDF"
            className="inline-flex items-center gap-1.5 rounded-md bg-cyan-500/15 px-2.5 py-1 text-[11px] font-semibold text-cyan-300 ring-1 ring-cyan-500/35 transition-colors hover:bg-cyan-500/25"
          >
            <Printer className="h-3.5 w-3.5" />
            Print PDF
          </button>
        )}
      </div>

      <div className="min-h-0 flex-1 space-y-4 overflow-x-hidden overflow-y-auto p-3.5">
        {loading && (
          <div className="flex items-center gap-2.5 rounded-lg bg-cyan-500/10 px-3 py-2.5 text-xs text-cyan-200 ring-1 ring-cyan-500/30">
            <Loader2 className="h-4 w-4 shrink-0 animate-spin text-cyan-400" />
            <span>Analyzing differences between selected dates...</span>
          </div>
        )}

        {error && (
          <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-200 ring-1 ring-rose-500/30">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <div className="space-y-2">
                <p className="leading-relaxed">{error}</p>
                {onRetryComparison && (
                  <button
                    type="button"
                    onClick={onRetryComparison}
                    className="rounded-md bg-rose-500/20 px-2.5 py-1 text-xs font-medium text-rose-200 transition-colors hover:bg-rose-500/30"
                  >
                    Retry comparison
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* SECTION 1: Selected Region */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold text-slate-200">Selected Region</h3>
            {selectedFeature && (
              <button
                type="button"
                onClick={() => onSelectRegion(null)}
                className="text-xs text-slate-400 transition-colors hover:text-slate-200"
              >
                Clear selection
              </button>
            )}
          </div>

          {!selectedFeature ? (
            <div className="rounded-lg border border-dashed border-slate-800 bg-slate-950/40 p-4 text-center">
              <MapPin className="mx-auto mb-1.5 h-4 w-4 text-slate-600" />
              <p className="text-xs font-medium text-slate-300">No region selected</p>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                Click any highlighted polygon on the map or choose one below to inspect it.
              </p>
            </div>
          ) : (
            <div className="space-y-3 rounded-lg bg-slate-950/80 p-3 ring-1 ring-amber-500/35">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="truncate text-sm font-semibold text-slate-100">
                    {selectedFeature.properties.classification ?? selectedFeature.properties.regionId}
                  </div>
                  <div className="font-mono text-[11px] text-amber-300">
                    {selectedFeature.properties.regionId}
                  </div>
                </div>
                <span
                  className="shrink-0 rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-semibold text-amber-300"
                  title="Model confidence that real ground change occurred here"
                >
                  {selectedConfPct !== null ? `Confidence: ${selectedConfPct}%` : 'Confidence N/A'}
                </span>
              </div>

              {selectedConfPct !== null && (
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-amber-400 transition-all"
                    style={{ width: `${selectedConfPct}%` }}
                  />
                </div>
              )}

              <div className="flex items-center justify-between rounded-md bg-slate-900/75 px-2.5 py-2 text-xs">
                <span className="text-slate-400">Estimated changed area</span>
                <span className="font-semibold text-slate-100">
                  {formatAreaSqM(selectedFeature.properties.areaSqM)}
                </span>
              </div>

              {selectedFeature.properties.notes && (
                <p className="text-[11px] leading-relaxed text-slate-400">
                  {selectedFeature.properties.notes}
                </p>
              )}
            </div>
          )}
        </section>

        {/* SECTION 2: Comparison Details */}
        <section className="space-y-2.5 border-t border-slate-800/70 pt-4">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold text-slate-200">Comparison Details</h3>
            {comparison && (
              <span className="text-[11px] text-slate-400">
                Total: <strong className="text-slate-200">{formatAreaSqM(displayedTotalAreaSqM)}</strong>
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2">
            <PreviewCard
              label="Before"
              sublabel={comparison?.t1Date ?? t1Scene?.acquisitionDate}
              url={beforePreviewUrl}
              accentClass="text-amber-300"
            />
            <PreviewCard
              label="After"
              sublabel={comparison?.t2Date ?? t2Scene?.acquisitionDate}
              url={afterPreviewUrl}
              accentClass="text-cyan-300"
            />
          </div>

          {maskPreviewUrl && (
            <PreviewCard
              label="Detected Change Mask"
              sublabel={selectedFeature ? selectedFeature.properties.regionId : 'Color-coded by class'}
              url={maskPreviewUrl}
              accentClass="text-emerald-300"
            />
          )}

          {/* Vegetation & Infrastructure Change Breakdown */}
          {comparison && (
            <div className="space-y-2.5 rounded-lg bg-slate-950/70 p-3 ring-1 ring-slate-800/80">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-200">
                  Vegetation &amp; Infrastructure Change
                </span>
                <span className="text-[11px] text-slate-400">
                  {passingFeatures.length} region{passingFeatures.length === 1 ? '' : 's'}
                </span>
              </div>

              {landCoverBreakdown.grandTotalSqM > 0 ? (
                <>
                  <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-900">
                    {landCoverBreakdown.items
                      .filter((item) => item.pct > 0)
                      .map((item) => (
                        <div
                          key={item.key}
                          className={`${item.barClass} transition-all`}
                          style={{ width: `${Math.max(item.pct, 2)}%` }}
                          title={`${item.label}: ${item.pct.toFixed(1)}% (${formatAreaSqM(item.areaSqM)})`}
                        />
                      ))}
                  </div>

                  <div className="space-y-1.5">
                    {landCoverBreakdown.items.map((item) => (
                      <div key={item.key} className="flex items-center justify-between text-[11px]">
                        <div className="flex items-center gap-1.5 text-slate-300">
                          <span className={`h-2 w-2 rounded-full ${item.dotClass}`} />
                          <span>{item.label}</span>
                          {item.count > 0 && (
                            <span className="text-slate-500">({item.count})</span>
                          )}
                        </div>
                        <div className="flex items-center gap-2 font-mono">
                          <span className="text-slate-200">{formatAreaSqM(item.areaSqM)}</span>
                          <span className="w-10 text-right text-slate-400">
                            {item.pct.toFixed(0)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <p className="text-[11px] text-slate-500">
                  No vegetation or infrastructure regions detected at the current confidence threshold.
                </p>
              )}

              {Object.keys(comparison.semanticTransitions).length > 0 && (
                <div className="mt-2 border-t border-slate-800/80 pt-2.5">
                  <div className="mb-1.5 flex items-center justify-between text-[11px]">
                    <span className="font-medium text-slate-300">Semantic Transitions (SECOND)</span>
                    <span className="text-slate-500">pixels</span>
                  </div>
                  <div className="space-y-1">
                    {Object.entries(comparison.semanticTransitions)
                      .sort(([, a], [, b]) => b - a)
                      .slice(0, 5)
                      .map(([label, px]) => (
                        <div
                          key={label}
                          className="flex items-center justify-between rounded bg-slate-900/70 px-2 py-1 text-[11px]"
                        >
                          <span className="truncate text-slate-300">
                            {label.replace(/\s*->\s*/g, ' → ').replace(/_/g, ' ')}
                          </span>
                          <span className="ml-2 shrink-0 font-mono text-cyan-300">
                            {px.toLocaleString()} px
                          </span>
                        </div>
                      ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Image Alignment Quality */}
          <div
            className="flex items-center justify-between rounded-lg bg-slate-950/70 px-3 py-2.5 text-xs ring-1 ring-slate-800/80"
            title="Measures how accurately the Before and After images line up pixel-for-pixel"
          >
            <div>
              <div className="flex items-center gap-1 text-slate-300">
                <span>Image alignment quality</span>
                <HelpCircle className="h-3 w-3 text-slate-500" />
              </div>
              <div className="mt-0.5 text-[11px] text-slate-500">{alignment.detail}</div>
            </div>
            <span className={`inline-flex items-center gap-1 font-semibold ${alignment.toneClass}`}>
              {comparison?.crsMatch !== false && comparison?.registrationErrorPx !== null && (
                <CheckCircle2 className="h-3.5 w-3.5" />
              )}
              {alignment.label}
            </span>
          </div>
        </section>

        {/* SECTION 3: Analysis Controls */}
        <section className="space-y-3 border-t border-slate-800/70 pt-4">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
            <h3>Analysis Controls</h3>
          </div>

          {/* Confidence Threshold */}
          <div
            className="rounded-lg bg-slate-950/70 p-3 ring-1 ring-slate-800/80"
            title="Filter out low-confidence detections below this percentage"
          >
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="confidence-threshold-slider" className="font-medium text-slate-200">
                Confidence threshold
              </label>
              <span className="rounded-md bg-slate-900 px-2 py-0.5 font-mono text-xs font-semibold text-cyan-300 ring-1 ring-slate-700/80">
                {Math.round(confidenceThreshold * 100)}%
              </span>
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              Only show changes at or above this confidence level
            </p>
            <input
              id="confidence-threshold-slider"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={confidenceThreshold}
              onChange={(e) => onThresholdChange(Number(e.target.value))}
              className="mt-2.5 w-full accent-cyan-400"
            />
            <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500">
              <span>0% (All)</span>
              <span className="text-slate-300">
                {passingFeatures.length} of {allFeatures.length} regions shown
              </span>
              <span>100%</span>
            </div>
          </div>

          {/* Change-region details list */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">
                Detected Change Regions ({passingFeatures.length})
              </span>
              {allFeatures.length > passingFeatures.length && (
                <span className="text-[11px] text-slate-500">
                  {allFeatures.length - passingFeatures.length} hidden
                </span>
              )}
            </div>

            {allFeatures.length === 0 ? (
              <div className="rounded-lg bg-slate-950/50 p-3 text-center text-xs text-slate-500 ring-1 ring-slate-800/70">
                {comparison
                  ? 'No change regions were detected in this comparison.'
                  : 'Run a comparison to list detected change regions.'}
              </div>
            ) : passingFeatures.length === 0 ? (
              <div className="rounded-lg bg-slate-950/50 p-3 text-xs text-slate-400 ring-1 ring-slate-800/70">
                No regions meet {Math.round(confidenceThreshold * 100)}% confidence. Lower the threshold above to view results.
              </div>
            ) : (
              <div className="space-y-1.5">
                {passingFeatures.map((f) => {
                  const id = f.properties.regionId
                  const active = id === selectedRegionId
                  const conf = f.properties.confidence
                  const confPct = conf !== null ? Math.round(conf * 100) : null
                  const cat = resolveFeatureCategory(f)
                  const catMeta = CATEGORY_META[cat]
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => onSelectRegion(id)}
                      className={`flex w-full items-center justify-between gap-2 rounded-lg px-3 py-2 text-left transition-colors ${
                        active
                          ? 'bg-amber-500/12 text-amber-200 ring-1 ring-amber-400/60'
                          : 'bg-slate-950/70 text-slate-200 ring-1 ring-slate-800/80 hover:bg-slate-900 hover:ring-slate-700'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className={`h-2 w-2 shrink-0 rounded-full ${catMeta.dotClass}`} />
                          <span className="truncate text-xs font-medium">
                            {f.properties.classification ?? catMeta.label}
                          </span>
                        </div>
                        <div className="mt-0.5 flex items-center gap-2 text-[11px] text-slate-400">
                          <span className="font-mono">{id}</span>
                          {f.properties.areaSqM !== null && (
                            <span>• {formatAreaSqM(f.properties.areaSqM)}</span>
                          )}
                        </div>
                      </div>
                      <span
                        className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                          active
                            ? 'bg-amber-500/20 text-amber-200'
                            : 'bg-cyan-500/10 text-cyan-300'
                        }`}
                      >
                        {confPct !== null ? `${confPct}%` : '—'}
                      </span>
                    </button>
                  )
                })}
              </div>
            )}
          </div>
        </section>
      </div>
    </aside>
  )
}
