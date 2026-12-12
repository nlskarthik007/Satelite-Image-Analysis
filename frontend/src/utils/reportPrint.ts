import type { ChangeCategory, ChangeFeature, ComparisonAnalysis, SatelliteScene } from '../types'
import { formatAreaSqM, formatBboxDetailed } from './geo'

interface PrintReportParams {
  comparison: ComparisonAnalysis
  t1Scene: SatelliteScene | null
  t2Scene: SatelliteScene | null
  confidenceThreshold: number
}

const CATEGORY_INFO: Record<
  ChangeCategory,
  { label: string; color: string; bg: string }
> = {
  infrastructure: {
    label: 'Infrastructure / Built-up',
    color: '#dc2626',
    bg: '#fee2e2',
  },
  vegetation_loss: {
    label: 'Vegetation Loss',
    color: '#d97706',
    bg: '#fef3c7',
  },
  vegetation_gain: {
    label: 'Vegetation Growth',
    color: '#059669',
    bg: '#d1fae5',
  },
  surface_change: {
    label: 'Other Surface Change',
    color: '#0284c7',
    bg: '#e0f2fe',
  },
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function resolveCategory(feature: ChangeFeature): ChangeCategory {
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

export function printComparisonReport({
  comparison,
  t1Scene,
  t2Scene,
  confidenceThreshold,
}: PrintReportParams): void {
  const allFeatures = comparison.geojson?.features ?? []
  const passingFeatures = allFeatures.filter((f) => {
    const c = f.properties.confidence
    return c === null || c >= confidenceThreshold
  })

  const featureAreas = passingFeatures
    .map((f) => f.properties.areaSqM)
    .filter((a): a is number => a !== null)
  const totalAreaSqM =
    allFeatures.length > 0 && featureAreas.length === passingFeatures.length
      ? featureAreas.reduce((sum, a) => sum + a, 0)
      : comparison.changedAreaSqM

  const totals: Record<ChangeCategory, { areaSqM: number; count: number }> = {
    infrastructure: { areaSqM: 0, count: 0 },
    vegetation_loss: { areaSqM: 0, count: 0 },
    vegetation_gain: { areaSqM: 0, count: 0 },
    surface_change: { areaSqM: 0, count: 0 },
  }
  let breakdownTotalSqM = 0
  for (const f of passingFeatures) {
    const cat = resolveCategory(f)
    const area = f.properties.areaSqM ?? 0
    totals[cat].areaSqM += area
    totals[cat].count += 1
    breakdownTotalSqM += area
  }

  const categoryRows = (
    ['infrastructure', 'vegetation_loss', 'vegetation_gain', 'surface_change'] as ChangeCategory[]
  )
    .map((key) => ({
      key,
      ...CATEGORY_INFO[key],
      areaSqM: totals[key].areaSqM,
      count: totals[key].count,
      pct: breakdownTotalSqM > 0 ? (totals[key].areaSqM / breakdownTotalSqM) * 100 : 0,
    }))
    .filter((item) => item.count > 0 || item.key !== 'surface_change')

  const t1Date = comparison.t1Date ?? t1Scene?.acquisitionDate ?? 'Unknown'
  const t2Date = comparison.t2Date ?? t2Scene?.acquisitionDate ?? 'Unknown'
  const locationLabel = (t2Scene?.locationName || t1Scene?.locationName || comparison.id).replace(
    /\s*\(\d{4}-\d{2}-\d{2}\)\s*$/,
    '',
  )
  const bboxText = comparison.bounds ? formatBboxDetailed(comparison.bounds) : 'Not reported'
  const regText =
    comparison.registrationErrorPx !== null
      ? `${comparison.registrationErrorPx.toFixed(2)} px`
      : 'N/A'
  const confText =
    comparison.confidenceScore !== null
      ? `${Math.round(comparison.confidenceScore * 100)}%`
      : 'N/A'

  const transitions = Object.entries(comparison.semanticTransitions ?? {})
    .sort(([, a], [, b]) => b - a)
    .slice(0, 10)

  const beforeUrl = comparison.t1ImageUrl ?? t1Scene?.imageUrl ?? null
  const afterUrl = comparison.t2ImageUrl ?? t2Scene?.imageUrl ?? null
  const maskUrl = comparison.maskOverlayUrl ?? null
  const generatedAt = new Date().toLocaleString()

  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Change Analysis Report - ${escapeHtml(comparison.id)}</title>
  <style>
    @page { size: A4; margin: 12mm; }
    * { box-sizing: border-box; -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #0f172a;
      background: #ffffff;
      font-size: 11px;
      line-height: 1.45;
    }
    .header {
      border-bottom: 2px solid #0891b2;
      padding-bottom: 10px;
      margin-bottom: 14px;
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
    }
    .header h1 { margin: 0; font-size: 18px; font-weight: 700; color: #0f172a; }
    .header .sub { margin-top: 2px; font-size: 11px; color: #475569; }
    .meta-right { text-align: right; font-size: 10px; color: #64748b; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-bottom: 14px;
    }
    .kpi {
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 8px 10px;
      background: #f8fafc;
    }
    .kpi .k-label { font-size: 9px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; font-weight: 600; }
    .kpi .k-val { font-size: 13px; font-weight: 700; color: #0f172a; margin-top: 2px; }
    .kpi .k-sub { font-size: 9px; color: #475569; margin-top: 1px; }
    .section { margin-bottom: 14px; break-inside: avoid; }
    .section h2 {
      margin: 0 0 8px 0;
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #0e7490;
      border-left: 3px solid #0891b2;
      padding-left: 7px;
    }
    .img-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
    }
    .img-card {
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      overflow: hidden;
      background: #ffffff;
    }
    .img-head {
      padding: 5px 8px;
      background: #f1f5f9;
      border-bottom: 1px solid #e2e8f0;
      display: flex;
      justify-content: space-between;
      font-size: 10px;
      font-weight: 600;
    }
    .img-card img {
      display: block;
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      background: #0f172a;
    }
    .no-img {
      aspect-ratio: 1 / 1;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #94a3b8;
      background: #f8fafc;
      font-size: 10px;
    }
    .bar {
      display: flex;
      height: 10px;
      border-radius: 999px;
      overflow: hidden;
      background: #e2e8f0;
      margin-bottom: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 10px;
    }
    th, td {
      border: 1px solid #cbd5e1;
      padding: 5px 7px;
      text-align: left;
    }
    th { background: #f1f5f9; font-weight: 600; color: #334155; }
    .dot {
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 999px;
      margin-right: 6px;
      vertical-align: middle;
    }
    .num { text-align: right; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
    .footer {
      margin-top: 14px;
      padding-top: 6px;
      border-top: 1px solid #e2e8f0;
      font-size: 9px;
      color: #64748b;
      display: flex;
      justify-content: space-between;
    }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Satellite Image Change Analysis Report</h1>
      <div class="sub">Location: <strong>${escapeHtml(locationLabel)}</strong> &bull; Bounds: ${escapeHtml(bboxText)}</div>
    </div>
    <div class="meta-right">
      <div><strong>Report ID:</strong> ${escapeHtml(comparison.id)}</div>
      <div><strong>Generated:</strong> ${escapeHtml(generatedAt)}</div>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k-label">Period Compared</div>
      <div class="k-val">${escapeHtml(t1Date)} &rarr; ${escapeHtml(t2Date)}</div>
      <div class="k-sub">Sentinel-2 L2A (10 m)</div>
    </div>
    <div class="kpi">
      <div class="k-label">Total Changed Area</div>
      <div class="k-val">${escapeHtml(formatAreaSqM(totalAreaSqM))}</div>
      <div class="k-sub">${passingFeatures.length} region${passingFeatures.length === 1 ? '' : 's'} (&ge; ${Math.round(confidenceThreshold * 100)}% conf.)</div>
    </div>
    <div class="kpi">
      <div class="k-label">Model Confidence</div>
      <div class="k-val">${escapeHtml(confText)}</div>
      <div class="k-sub">Siamese U-Net (OSCD 10m)</div>
    </div>
    <div class="kpi">
      <div class="k-label">Image Alignment</div>
      <div class="k-val">${escapeHtml(regText)}</div>
      <div class="k-sub">${comparison.crsMatch !== false ? 'CRS matched' : 'CRS mismatch'}</div>
    </div>
  </div>

  <div class="section">
    <h2>Imagery &amp; Detected Change Mask</h2>
    <div class="img-grid">
      <div class="img-card">
        <div class="img-head"><span style="color:#b45309;">Before</span><span>${escapeHtml(t1Date)}</span></div>
        ${beforeUrl ? `<img src="${escapeHtml(beforeUrl)}" alt="Before imagery" />` : `<div class="no-img">Unavailable</div>`}
      </div>
      <div class="img-card">
        <div class="img-head"><span style="color:#0e7490;">After</span><span>${escapeHtml(t2Date)}</span></div>
        ${afterUrl ? `<img src="${escapeHtml(afterUrl)}" alt="After imagery" />` : `<div class="no-img">Unavailable</div>`}
      </div>
      <div class="img-card">
        <div class="img-head"><span style="color:#047857;">Change Mask</span><span>Color-coded</span></div>
        ${maskUrl ? `<img src="${escapeHtml(maskUrl)}" alt="Change mask" />` : `<div class="no-img">Unavailable</div>`}
      </div>
    </div>
  </div>

  <div class="section">
    <h2>Vegetation &amp; Infrastructure Breakdown</h2>
    ${
      breakdownTotalSqM > 0
        ? `
      <div class="bar">
        ${categoryRows
          .filter((r) => r.pct > 0)
          .map(
            (r) =>
              `<div style="width:${Math.max(r.pct, 1.5).toFixed(2)}%;background:${r.color};" title="${escapeHtml(r.label)}"></div>`,
          )
          .join('')}
      </div>
      <table>
        <thead>
          <tr><th>Land-Cover Change Class</th><th class="num">Regions</th><th class="num">Area</th><th class="num">Share</th></tr>
        </thead>
        <tbody>
          ${categoryRows
            .map(
              (r) => `
            <tr>
              <td><span class="dot" style="background:${r.color};"></span>${escapeHtml(r.label)}</td>
              <td class="num">${r.count}</td>
              <td class="num">${escapeHtml(formatAreaSqM(r.areaSqM))}</td>
              <td class="num">${r.pct.toFixed(1)}%</td>
            </tr>`,
            )
            .join('')}
        </tbody>
      </table>`
        : `<p style="color:#64748b;">No vegetation or infrastructure change regions met the ${Math.round(confidenceThreshold * 100)}% confidence threshold.</p>`
    }
  </div>

  ${
    transitions.length > 0
      ? `
  <div class="section">
    <h2>Semantic Land-Cover Transitions (SECOND Model)</h2>
    <table>
      <thead>
        <tr><th>Transition (From &rarr; To)</th><th class="num">Changed Pixels</th></tr>
      </thead>
      <tbody>
        ${transitions
          .map(
            ([label, px]) => `
          <tr>
            <td>${escapeHtml(label.replace(/\s*->\s*/g, ' → ').replace(/_/g, ' '))}</td>
            <td class="num">${px.toLocaleString()} px</td>
          </tr>`,
          )
          .join('')}
      </tbody>
    </table>
  </div>`
      : ''
  }

  ${
    passingFeatures.length > 0
      ? `
  <div class="section">
    <h2>Detected Change Regions (${passingFeatures.length})</h2>
    <table>
      <thead>
        <tr><th>Region ID</th><th>Classification</th><th class="num">Area</th><th class="num">Confidence</th></tr>
      </thead>
      <tbody>
        ${passingFeatures
          .slice(0, 30)
          .map((f) => {
            const cat = resolveCategory(f)
            const info = CATEGORY_INFO[cat]
            const conf = f.properties.confidence !== null ? `${Math.round(f.properties.confidence * 100)}%` : 'N/A'
            return `
          <tr>
            <td><strong>${escapeHtml(f.properties.regionId)}</strong></td>
            <td><span class="dot" style="background:${info.color};"></span>${escapeHtml(f.properties.classification ?? info.label)}</td>
            <td class="num">${escapeHtml(formatAreaSqM(f.properties.areaSqM))}</td>
            <td class="num">${conf}</td>
          </tr>`
          })
          .join('')}
      </tbody>
    </table>
    ${passingFeatures.length > 30 ? `<div style="margin-top:4px;font-size:9px;color:#64748b;">Showing top 30 of ${passingFeatures.length} regions.</div>` : ''}
  </div>`
      : ''
  }

  <div class="footer">
    <span>sat_TS &bull; Satellite Image Search &amp; Change Analysis</span>
    <span>Confidence filter: &ge; ${Math.round(confidenceThreshold * 100)}% (${passingFeatures.length}/${allFeatures.length} regions)</span>
  </div>
</body>
</html>`

  const iframe = document.createElement('iframe')
  iframe.style.position = 'fixed'
  iframe.style.right = '0'
  iframe.style.bottom = '0'
  iframe.style.width = '0'
  iframe.style.height = '0'
  iframe.style.border = '0'
  iframe.setAttribute('aria-hidden', 'true')
  document.body.appendChild(iframe)

  const doc = iframe.contentWindow?.document
  if (!doc || !iframe.contentWindow) {
    iframe.remove()
    return
  }

  doc.open()
  doc.write(html)
  doc.close()

  let printed = false
  const triggerPrint = () => {
    if (printed) return
    printed = true
    const win = iframe.contentWindow
    if (!win) {
      iframe.remove()
      return
    }
    const cleanup = () => {
      setTimeout(() => iframe.remove(), 500)
    }
    win.addEventListener('afterprint', cleanup, { once: true })
    setTimeout(cleanup, 60000)
    win.focus()
    win.print()
  }

  const imgs = Array.from(doc.images)
  if (imgs.length === 0) {
    setTimeout(triggerPrint, 80)
    return
  }

  let pending = imgs.length
  const onAssetDone = () => {
    pending -= 1
    if (pending <= 0) {
      setTimeout(triggerPrint, 80)
    }
  }
  for (const img of imgs) {
    if (img.complete) {
      onAssetDone()
    } else {
      img.addEventListener('load', onAssetDone, { once: true })
      img.addEventListener('error', onAssetDone, { once: true })
    }
  }
  setTimeout(triggerPrint, 2500)
}
