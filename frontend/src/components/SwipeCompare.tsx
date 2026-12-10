import { useCallback, useRef, useState } from 'react'
import { Eye, EyeOff, GripVertical, ImageOff, RotateCcw } from 'lucide-react'

interface SwipeCompareProps {
  beforeUrl: string | null
  afterUrl: string | null
  maskOverlayUrl?: string | null
  beforeLabel?: string
  afterLabel?: string
  beforeId?: string
  afterId?: string
}

export function SwipeCompare({
  beforeUrl,
  afterUrl,
  maskOverlayUrl = null,
  beforeLabel = 'Before (T1)',
  afterLabel = 'After (T2)',
  beforeId,
  afterId,
}: SwipeCompareProps) {
  const stageRef = useRef<HTMLDivElement | null>(null)
  const [splitPercent, setSplitPercent] = useState<number>(50)
  const [dragging, setDragging] = useState<boolean>(false)
  const [showMask, setShowMask] = useState<boolean>(false)
  const [failedBeforeUrl, setFailedBeforeUrl] = useState<string | null>(null)
  const [failedAfterUrl, setFailedAfterUrl] = useState<string | null>(null)

  const beforeFailed = Boolean(beforeUrl && failedBeforeUrl === beforeUrl)
  const afterFailed = Boolean(afterUrl && failedAfterUrl === afterUrl)

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const el = stageRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (rect.width <= 0) return
    const pct = ((clientX - rect.left) / rect.width) * 100
    setSplitPercent(Math.max(0, Math.min(100, Number(pct.toFixed(2)))))
  }, [])

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    setDragging(true)
    updateSplitFromClientX(e.clientX)
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return
    updateSplitFromClientX(e.clientX)
  }

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }
    setDragging(false)
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 10 : 2
    if (e.key === 'ArrowLeft') {
      e.preventDefault()
      setSplitPercent((prev) => Math.max(0, prev - step))
    } else if (e.key === 'ArrowRight') {
      e.preventDefault()
      setSplitPercent((prev) => Math.min(100, prev + step))
    } else if (e.key === 'Home') {
      e.preventDefault()
      setSplitPercent(0)
    } else if (e.key === 'End') {
      e.preventDefault()
      setSplitPercent(100)
    }
  }

  const hasBefore = Boolean(beforeUrl) && !beforeFailed
  const hasAfter = Boolean(afterUrl) && !afterFailed

  return (
    <div className="flex h-full w-full flex-col bg-slate-950">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-900/90 px-3 py-2 text-xs">
        <div className="flex items-center gap-3">
          <span className="text-[11px] font-semibold tracking-wider text-slate-300 uppercase">
            Bi-Temporal Swipe
          </span>
          <span className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[10px] text-slate-300">
            Split: {Math.round(splitPercent)}%
          </span>
        </div>

        <div className="flex items-center gap-2">
          {maskOverlayUrl && (
            <button
              type="button"
              onClick={() => setShowMask((prev) => !prev)}
              className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] transition-colors ${
                showMask
                  ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                  : 'border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200'
              }`}
            >
              {showMask ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
              Mask Overlay
            </button>
          )}

          <button
            type="button"
            onClick={() => setSplitPercent(50)}
            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-300"
          >
            <RotateCcw className="h-3 w-3" />
            50 / 50
          </button>
        </div>
      </div>

      {/* Comparison Stage */}
      <div className="flex min-h-0 flex-1 items-center justify-center p-3">
        {!beforeUrl && !afterUrl ? (
          <div className="flex flex-col items-center justify-center rounded-md border border-dashed border-slate-800 bg-slate-900/40 px-8 py-12 text-center">
            <ImageOff className="mb-2 h-7 w-7 text-slate-600" />
            <p className="text-xs font-medium text-slate-300">No Before / After imagery available</p>
            <p className="mt-1 max-w-xs text-[11px] text-slate-500">
              Select a T1 (Before) and T2 (After) scene pair from the search sidebar to compare imagery.
            </p>
          </div>
        ) : (
          <div
            ref={stageRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className="relative aspect-[4/3] max-h-full w-full max-w-4xl cursor-ew-resize overflow-hidden rounded border border-slate-800 bg-slate-900 select-none touch-none"
          >
            {/* Base Layer: AFTER (T2) */}
            <div className="absolute inset-0 flex items-center justify-center bg-slate-950">
              {hasAfter ? (
                <img
                  src={afterUrl!}
                  alt={`${afterLabel} ${afterId ?? ''}`}
                  draggable={false}
                  onError={() => setFailedAfterUrl(afterUrl)}
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="flex flex-col items-center gap-1.5 text-slate-500">
                  <ImageOff className="h-6 w-6" />
                  <span className="text-xs">After (T2) image unavailable</span>
                </div>
              )}
            </div>

            {/* Clipped Overlay Layer: BEFORE (T1) */}
            <div
              className="absolute inset-0 flex items-center justify-center bg-slate-950"
              style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
            >
              {hasBefore ? (
                <img
                  src={beforeUrl!}
                  alt={`${beforeLabel} ${beforeId ?? ''}`}
                  draggable={false}
                  onError={() => setFailedBeforeUrl(beforeUrl)}
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="flex flex-col items-center gap-1.5 text-slate-500">
                  <ImageOff className="h-6 w-6" />
                  <span className="text-xs">Before (T1) image unavailable</span>
                </div>
              )}
            </div>

            {/* Optional Aligned Change Mask Overlay */}
            {showMask && maskOverlayUrl && (
              <img
                src={maskOverlayUrl}
                alt="Change mask overlay"
                draggable={false}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-45 mix-blend-screen"
              />
            )}

            {/* Corner Labels */}
            <div className="pointer-events-none absolute top-2.5 left-2.5 z-10 rounded border border-amber-500/40 bg-slate-950/85 px-2 py-1 backdrop-blur-xs">
              <div className="font-mono text-[10px] font-semibold text-amber-300 uppercase">
                {beforeLabel}
              </div>
              {beforeId && <div className="font-mono text-[9px] text-slate-400">{beforeId}</div>}
            </div>

            <div className="pointer-events-none absolute top-2.5 right-2.5 z-10 rounded border border-cyan-500/40 bg-slate-950/85 px-2 py-1 text-right backdrop-blur-xs">
              <div className="font-mono text-[10px] font-semibold text-cyan-300 uppercase">
                {afterLabel}
              </div>
              {afterId && <div className="font-mono text-[9px] text-slate-400">{afterId}</div>}
            </div>

            {/* Draggable Vertical Divider Line & Handle */}
            <div
              role="slider"
              tabIndex={0}
              aria-label="Before and After comparison divider"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(splitPercent)}
              onKeyDown={handleKeyDown}
              style={{ left: `${splitPercent}%` }}
              className="absolute inset-y-0 z-20 -translate-x-1/2 focus:outline-none"
            >
              <div className="h-full w-0.5 bg-slate-100 shadow-[0_0_8px_rgba(15,23,42,0.9)]" />
              <div
                className={`absolute top-1/2 left-1/2 flex h-9 w-6 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded border bg-slate-950/95 shadow-md transition-colors ${
                  dragging
                    ? 'border-cyan-400 text-cyan-300'
                    : 'border-slate-500 text-slate-200 hover:border-cyan-400 hover:text-cyan-300'
                }`}
              >
                <GripVertical className="h-4 w-4" />
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
