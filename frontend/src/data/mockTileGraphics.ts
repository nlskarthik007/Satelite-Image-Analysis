import type { BoundingBox, GeoJsonGeometry } from '../types'

export type SceneTheme = 'urban' | 'water' | 'forest' | 'industrial'

interface GraphicChangeShape {
  id: string
  geometry: GeoJsonGeometry
  kind: 'building' | 'clearing' | 'water-loss' | 'port-pad'
}

function encodeSvgDataUri(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`
}

function projectToSvg(
  lon: number,
  lat: number,
  bbox: BoundingBox,
  width: number,
  height: number,
): [number, number] {
  const [minLon, minLat, maxLon, maxLat] = bbox
  const x = ((lon - minLon) / (maxLon - minLon)) * width
  const y = ((maxLat - lat) / (maxLat - minLat)) * height
  return [Number(x.toFixed(1)), Number(y.toFixed(1))]
}

function geometryToSvgPath(
  geometry: GeoJsonGeometry,
  bbox: BoundingBox,
  width: number,
  height: number,
): string {
  const rings = geometry.type === 'Polygon' ? [geometry.coordinates[0]] : geometry.coordinates.map((p) => p[0])
  return rings
    .map((ring) => {
      if (!ring || ring.length === 0) return ''
      const pts = ring.map(([lon, lat]) => projectToSvg(lon, lat, bbox, width, height))
      return `M ${pts.map(([x, y]) => `${x} ${y}`).join(' L ')} Z`
    })
    .filter(Boolean)
    .join(' ')
}

function getThemePalette(theme: SceneTheme) {
  switch (theme) {
    case 'urban':
      return {
        bg: '#1c2621',
        terrainA: '#233128',
        terrainB: '#2d3b2f',
        road: '#49525a',
        water: '#153447',
        existingBlock: '#525c66',
        afterFill: '#9aa5b1',
        afterRoof: '#cbd5e1',
      }
    case 'water':
      return {
        bg: '#1c2b26',
        terrainA: '#28392e',
        terrainB: '#354534',
        road: '#545b58',
        water: '#11415a',
        existingBlock: '#425148',
        afterFill: '#8b7355',
        afterRoof: '#a68b67',
      }
    case 'forest':
      return {
        bg: '#13261b',
        terrainA: '#193524',
        terrainB: '#20422d',
        road: '#4e463a',
        water: '#133744',
        existingBlock: '#284d35',
        afterFill: '#7a5f42',
        afterRoof: '#947654',
      }
    case 'industrial':
      return {
        bg: '#1d2228',
        terrainA: '#242b33',
        terrainB: '#2c343d',
        road: '#48505a',
        water: '#132f42',
        existingBlock: '#4e5863',
        afterFill: '#b0bac4',
        afterRoof: '#dbe2ea',
      }
  }
}

function renderBaseTerrain(theme: SceneTheme, width: number, height: number): string {
  const p = getThemePalette(theme)
  const gridLines: string[] = []
  for (let x = 64; x < width; x += 64) {
    gridLines.push(`<line x1="${x}" y1="0" x2="${x}" y2="${height}" stroke="#ffffff" stroke-opacity="0.04" stroke-width="1"/>`)
  }
  for (let y = 64; y < height; y += 64) {
    gridLines.push(`<line x1="0" y1="${y}" x2="${width}" y2="${y}" stroke="#ffffff" stroke-opacity="0.04" stroke-width="1"/>`)
  }

  if (theme === 'water') {
    return `
      <rect width="${width}" height="${height}" fill="${p.bg}"/>
      <path d="M 0 ${height * 0.25} Q ${width * 0.35} ${height * 0.18}, ${width * 0.65} ${height * 0.32} T ${width} ${height * 0.28} L ${width} ${height} L 0 ${height} Z" fill="${p.terrainA}"/>
      <path d="M 0 0 L ${width} 0 L ${width} ${height * 0.56} Q ${width * 0.65} ${height * 0.64}, ${width * 0.32} ${height * 0.48} T 0 ${height * 0.58} Z" fill="${p.water}"/>
      <path d="M 0 ${height * 0.58} Q ${width * 0.32} ${height * 0.48}, ${width * 0.65} ${height * 0.64} T ${width} ${height * 0.56}" fill="none" stroke="#2c6f8a" stroke-width="2" stroke-opacity="0.5"/>
      <path d="M 0 ${height * 0.82} L ${width} ${height * 0.74}" stroke="${p.road}" stroke-width="5"/>
      ${gridLines.join('')}
    `
  }

  if (theme === 'forest') {
    return `
      <rect width="${width}" height="${height}" fill="${p.bg}"/>
      <circle cx="${width * 0.22}" cy="${height * 0.3}" r="140" fill="${p.terrainA}"/>
      <circle cx="${width * 0.72}" cy="${height * 0.62}" r="170" fill="${p.terrainB}"/>
      <circle cx="${width * 0.5}" cy="${height * 0.22}" r="110" fill="${p.terrainB}" fill-opacity="0.8"/>
      <path d="M 0 ${height * 0.68} Q ${width * 0.45} ${height * 0.58}, ${width} ${height * 0.42}" fill="none" stroke="${p.water}" stroke-width="14"/>
      <path d="M ${width * 0.14} 0 L ${width * 0.24} ${height}" stroke="${p.road}" stroke-width="4" stroke-dasharray="10 4"/>
      ${gridLines.join('')}
    `
  }

  // urban or industrial
  return `
    <rect width="${width}" height="${height}" fill="${p.bg}"/>
    <rect x="24" y="24" width="220" height="170" rx="4" fill="${p.terrainA}"/>
    <rect x="280" y="30" width="320" height="190" rx="4" fill="${p.terrainB}"/>
    <rect x="40" y="240" width="240" height="200" rx="4" fill="${p.terrainB}"/>
    <rect x="320" y="260" width="290" height="190" rx="4" fill="${p.terrainA}"/>
    ${theme === 'industrial' ? `<rect x="0" y="0" width="${width}" height="74" fill="${p.water}"/>` : ''}
    <path d="M 0 ${height * 0.46} L ${width} ${height * 0.46}" stroke="${p.road}" stroke-width="9"/>
    <path d="M ${width * 0.42} 0 L ${width * 0.42} ${height}" stroke="${p.road}" stroke-width="8"/>
    <path d="M 0 ${height * 0.22} L ${width} ${height * 0.22}" stroke="${p.road}" stroke-width="4"/>
    <path d="M ${width * 0.78} 0 L ${width * 0.78} ${height}" stroke="${p.road}" stroke-width="4"/>
    <rect x="70" y="64" width="44" height="26" fill="${p.existingBlock}"/>
    <rect x="128" y="64" width="52" height="26" fill="${p.existingBlock}"/>
    <rect x="70" y="130" width="88" height="32" fill="${p.existingBlock}"/>
    <rect x="64" y="280" width="60" height="40" fill="${p.existingBlock}"/>
    <rect x="142" y="280" width="54" height="40" fill="${p.existingBlock}"/>
    ${gridLines.join('')}
  `
}

function renderAfterShapes(
  theme: SceneTheme,
  shapes: GraphicChangeShape[],
  bbox: BoundingBox,
  width: number,
  height: number,
): string {
  const p = getThemePalette(theme)
  return shapes
    .map((shape) => {
      const pathD = geometryToSvgPath(shape.geometry, bbox, width, height)
      if (!pathD) return ''
      if (shape.kind === 'water-loss') {
        return `<path d="${pathD}" fill="${p.afterFill}" stroke="#b89d76" stroke-width="1.5"/>`
      }
      if (shape.kind === 'clearing') {
        return `<path d="${pathD}" fill="${p.afterFill}" stroke="#a88b68" stroke-width="1.5" stroke-dasharray="4 2"/>`
      }
      return `
        <path d="${pathD}" fill="${p.afterFill}" stroke="#e2e8f0" stroke-width="1.4"/>
        <path d="${pathD}" fill="${p.afterRoof}" fill-opacity="0.35"/>
      `
    })
    .join('')
}

function renderMaskShapes(
  shapes: GraphicChangeShape[],
  bbox: BoundingBox,
  width: number,
  height: number,
): string {
  return shapes
    .map((shape) => {
      const pathD = geometryToSvgPath(shape.geometry, bbox, width, height)
      if (!pathD) return ''
      return `<path d="${pathD}" fill="#22d3ee" fill-opacity="0.72" stroke="#67e8f9" stroke-width="2"/>`
    })
    .join('')
}

export interface GeneratedScenePairAssets {
  t1Url: string
  t2Url: string
  maskUrl: string
  regionPreviews: Record<
    string,
    {
      beforeUrl: string
      afterUrl: string
      maskUrl: string
    }
  >
}

function computePolygonViewBox(
  geometry: GeoJsonGeometry,
  bbox: BoundingBox,
  width: number,
  height: number,
): string {
  const rings = geometry.type === 'Polygon' ? [geometry.coordinates[0]] : geometry.coordinates.map((p) => p[0])
  const pts = rings.flat().map(([lon, lat]) => projectToSvg(lon, lat, bbox, width, height))
  if (pts.length === 0) return `0 0 ${width} ${height}`
  const xs = pts.map((pt) => pt[0])
  const ys = pts.map((pt) => pt[1])
  const minX = Math.min(...xs)
  const maxX = Math.max(...xs)
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys)
  const pad = Math.max(28, Math.max(maxX - minX, maxY - minY) * 0.65)
  const vx = Math.max(0, minX - pad)
  const vy = Math.max(0, minY - pad)
  const vw = Math.min(width - vx, maxX - minX + pad * 2)
  const vh = Math.min(height - vy, maxY - minY + pad * 2)
  return `${vx.toFixed(1)} ${vy.toFixed(1)} ${Math.max(48, vw).toFixed(1)} ${Math.max(48, vh).toFixed(1)}`
}

export function buildMockScenePairAssets(
  theme: SceneTheme,
  bbox: BoundingBox,
  shapes: GraphicChangeShape[],
): GeneratedScenePairAssets {
  const width = 640
  const height = 480
  const terrain = renderBaseTerrain(theme, width, height)
  const afterOverlay = renderAfterShapes(theme, shapes, bbox, width, height)
  const maskOverlay = renderMaskShapes(shapes, bbox, width, height)

  const t1Svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">${terrain}</svg>`
  const t2Svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">${terrain}${afterOverlay}</svg>`
  const maskSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}"><rect width="${width}" height="${height}" fill="#090d14"/>${maskOverlay}</svg>`

  const regionPreviews: Record<string, { beforeUrl: string; afterUrl: string; maskUrl: string }> = {}
  for (const shape of shapes) {
    const vb = computePolygonViewBox(shape.geometry, bbox, width, height)
    const targetPath = geometryToSvgPath(shape.geometry, bbox, width, height)
    const reticle = `<path d="${targetPath}" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="3 2"/>`

    regionPreviews[shape.id] = {
      beforeUrl: encodeSvgDataUri(
        `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vb}" width="240" height="180">${terrain}${reticle}</svg>`,
      ),
      afterUrl: encodeSvgDataUri(
        `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vb}" width="240" height="180">${terrain}${afterOverlay}${reticle}</svg>`,
      ),
      maskUrl: encodeSvgDataUri(
        `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vb}" width="240" height="180"><rect width="${width}" height="${height}" fill="#090d14"/>${maskOverlay}${reticle}</svg>`,
      ),
    }
  }

  return {
    t1Url: encodeSvgDataUri(t1Svg),
    t2Url: encodeSvgDataUri(t2Svg),
    maskUrl: encodeSvgDataUri(maskSvg),
    regionPreviews,
  }
}
