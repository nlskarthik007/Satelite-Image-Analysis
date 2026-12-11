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
  beforeLabel = 'Before',
  afterLabel = 'After',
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
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-slate-900/75 px-3.5 py-2 text-xs">
        <div className="flex items-center gap-2.5">
          <span className="font-semibold text-slate-200">Before &amp; After Swipe</span>
          <span className="hidden text-slate-400 sm:inline">
            Drag the divider left or right to reveal changes
          </span>
        </div>

        <div className="flex items-center gap-2">
          {maskOverlayUrl && (
            <button
              type="button"
              onClick={() => setShowMask((prev) => !prev)}
              title="Overlay the detected change mask on top of the swipe view"
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
                showMask
                  ? 'bg-cyan-500/15 text-cyan-300 ring-1 ring-cyan-500/40'
                  : 'bg-slate-950 text-slate-400 ring-1 ring-slate-800 hover:text-slate-200'
              }`}
            >
              {showMask ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              Change Mask
            </button>
          )}

          <button
            type="button"
            onClick={() => setSplitPercent(50)}
            title="Reset divider to center (50%)"
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-800/90 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition-colors hover:bg-slate-700 hover:text-cyan-300"
          >
            <RotateCcw className="h-3 w-3" />
            Center (50%)
          </button>
        </div>
      </div>

      {/* Comparison Stage */}
      <div className="flex min-h-0 flex-1 items-center justify-center p-4">
        {!beforeUrl && !afterUrl ? (
          <div className="flex max-w-sm flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/35 px-8 py-12 text-center">
            <ImageOff className="mb-3 h-7 w-7 text-slate-600" />
            <p className="text-sm font-medium text-slate-200">No comparison imagery loaded</p>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
              Pick a Before and After scene from the search sidebar, then click Compare Dates to inspect them side by side.
            </p>
          </div>
        ) : (
          <div
            ref={stageRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className="relative aspect-[4/3] max-h-full w-full max-w-4xl cursor-ew-resize overflow-hidden rounded-lg bg-slate-900 ring-1 ring-slate-800 select-none touch-none"
          >
            {/* Base Layer: AFTER */}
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
                  <span className="text-xs">After image unavailable</span>
                </div>
              )}
            </div>

            {/* Clipped Overlay Layer: BEFORE */}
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
                  <span className="text-xs">Before image unavailable</span>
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
            <div className="pointer-events-none absolute top-3 left-3 z-10 rounded-md bg-slate-950/85 px-2.5 py-1.5 ring-1 ring-amber-500/40 backdrop-blur-xs">
              <div className="text-[11px] font-semibold text-amber-300">{beforeLabel}</div>
              {beforeId && <div className="font-mono text-[10px] text-slate-400">{beforeId}</div>}
            </div>

            <div className="pointer-events-none absolute top-3 right-3 z-10 rounded-md bg-slate-950/85 px-2.5 py-1.5 text-right ring-1 ring-cyan-500/40 backdrop-blur-xs">
              <div className="text-[11px] font-semibold text-cyan-300">{afterLabel}</div>
              {afterId && <div className="font-mono text-[10px] text-slate-400">{afterId}</div>}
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
                className={`absolute top-1/2 left-1/2 flex h-10 w-6 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-md bg-slate-950/95 ring-1 shadow-md transition-colors ${
                  dragging
                    ? 'text-cyan-300 ring-cyan-400'
                    : 'text-slate-200 ring-slate-500 hover:text-cyan-300 hover:ring-cyan-400'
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
