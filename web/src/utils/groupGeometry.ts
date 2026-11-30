import type { GroupShape, MappedLED3D } from '../types'

/** Standard ray-casting 2D point-in-polygon test. */
export function pointInPolygon2D(px: number, py: number, poly: [number, number][]): boolean {
  const n = poly.length
  if (n < 3) return false
  let inside = false
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i][0]
    const yi = poly[i][1]
    const xj = poly[j][0]
    const yj = poly[j][1]
    const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi || 1e-12) + xi
    if (intersect) inside = !inside
  }
  return inside
}

/** Monotone-chain 2D convex hull on (x, z) points, optionally padded radially outward. */
export function convexHullXZ(pts: [number, number][], pad = 0.03): [number, number][] {
  if (pts.length < 3) return pts
  const sorted = [...pts].sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]))
  const cross = (o: [number, number], a: [number, number], b: [number, number]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

  const lower: [number, number][] = []
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop()
    }
    lower.push(p)
  }
  const upper: [number, number][] = []
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i]
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop()
    }
    upper.push(p)
  }
  upper.pop()
  lower.pop()
  const hull = lower.concat(upper)
  if (hull.length < 3 || pad <= 0) return hull

  let cx = 0
  let cz = 0
  for (const [x, z] of hull) {
    cx += x
    cz += z
  }
  cx /= hull.length
  cz /= hull.length
  return hull.map(([x, z]) => {
    const dx = x - cx
    const dz = z - cz
    const len = Math.hypot(dx, dz) || 1
    return [x + (dx / len) * pad, z + (dz / len) * pad] as [number, number]
  })
}

/** Return sorted global_ids of all mapped LEDs inside a 3D GroupShape (matches host capture_led_ids_in_shape). */
export function captureLedIdsInShape(leds: MappedLED3D[], shape: GroupShape): number[] {
  const out: number[] = []
  if (shape.kind === 'sphere') {
    const [cx, cy, cz] = shape.center
    const r = Math.max(0.01, shape.radius)
    const r2 = r * r
    for (let i = 0; i < leds.length; i++) {
      const l = leds[i]
      if (l.source === 'unmapped') continue
      const dx = l.x - cx
      const dy = l.y - cy
      const dz = l.z - cz
      if (dx * dx + dy * dy + dz * dz <= r2) out.push(l.global_id)
    }
    return out.sort((a, b) => a - b)
  }

  if (shape.kind === 'prism') {
    const poly = shape.polygon_xz
    if (!poly || poly.length < 3) return []
    const yLo = Math.min(shape.y_min, shape.y_max)
    const yHi = Math.max(shape.y_min, shape.y_max)
    let xLo = Infinity
    let xHi = -Infinity
    let zLo = Infinity
    let zHi = -Infinity
    for (const [x, z] of poly) {
      if (x < xLo) xLo = x
      if (x > xHi) xHi = x
      if (z < zLo) zLo = z
      if (z > zHi) zHi = z
    }
    for (let i = 0; i < leds.length; i++) {
      const l = leds[i]
      if (l.source === 'unmapped') continue
      if (l.y < yLo || l.y > yHi || l.x < xLo || l.x > xHi || l.z < zLo || l.z > zHi) continue
      if (pointInPolygon2D(l.x, l.z, poly)) out.push(l.global_id)
    }
    return out.sort((a, b) => a - b)
  }

  // Oriented 3D box (rotated around Y by yaw_deg)
  const [cx, cy, cz] = shape.center
  const hx = Math.max(0.02, shape.size[0]) * 0.5
  const hy = Math.max(0.02, shape.size[1]) * 0.5
  const hz = Math.max(0.02, shape.size[2]) * 0.5
  const yaw = (-shape.yaw_deg * Math.PI) / 180
  const cosY = Math.cos(yaw)
  const sinY = Math.sin(yaw)
  for (let i = 0; i < leds.length; i++) {
    const l = leds[i]
    if (l.source === 'unmapped') continue
    const dy = l.y - cy
    if (Math.abs(dy) > hy) continue
    const dx = l.x - cx
    const dz = l.z - cz
    const rx = dx * cosY + dz * sinY
    const rz = -dx * sinY + dz * cosY
    if (Math.abs(rx) <= hx && Math.abs(rz) <= hz) out.push(l.global_id)
  }
  return out.sort((a, b) => a - b)
}

function boundsOfLeds(leds: MappedLED3D[]) {
  let minX = Infinity, minY = Infinity, minZ = Infinity
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity
  for (const l of leds) {
    if (l.x < minX) minX = l.x
    if (l.y < minY) minY = l.y
    if (l.z < minZ) minZ = l.z
    if (l.x > maxX) maxX = l.x
    if (l.y > maxY) maxY = l.y
    if (l.z > maxZ) maxZ = l.z
  }
  return { minX, minY, minZ, maxX, maxY, maxZ }
}

const r3 = (v: number) => Math.round(v * 1000) / 1000

/** Auto-fit an editable 3D Box around target LEDs (or scene center if empty). */
export function fitBoxForLeds(targetLeds: MappedLED3D[], allLeds: MappedLED3D[]): GroupShape {
  const src = targetLeds.length > 0 ? targetLeds : allLeds
  if (src.length === 0) {
    return {
      kind: 'box',
      center: [0, 0, 0],
      size: [0.6, 0.6, 0.6],
      yaw_deg: 0,
      radius: 0.35,
      polygon_xz: [],
      y_min: -0.3,
      y_max: 0.3,
    }
  }
  const b = boundsOfLeds(src)
  const shrink = targetLeds.length > 0 ? 1.0 : 0.45
  const pad = targetLeds.length > 0 ? 0.06 : 0.0
  const sx = Math.max(0.18, (b.maxX - b.minX) * shrink + pad)
  const sy = Math.max(0.18, (b.maxY - b.minY) * shrink + pad)
  const sz = Math.max(0.18, (b.maxZ - b.minZ) * shrink + pad)
  const cx = (b.minX + b.maxX) * 0.5
  const cy = (b.minY + b.maxY) * 0.5
  const cz = (b.minZ + b.maxZ) * 0.5
  return {
    kind: 'box',
    center: [r3(cx), r3(cy), r3(cz)],
    size: [r3(sx), r3(sy), r3(sz)],
    yaw_deg: 0,
    radius: r3(Math.max(sx, sy, sz) * 0.5),
    polygon_xz: [],
    y_min: r3(cy - sy * 0.5),
    y_max: r3(cy + sy * 0.5),
  }
}

/** Auto-fit an editable 3D Sphere around target LEDs (or scene center if empty). */
export function fitSphereForLeds(targetLeds: MappedLED3D[], allLeds: MappedLED3D[]): GroupShape {
  const box = fitBoxForLeds(targetLeds, allLeds)
  const rad = Math.max(0.14, Math.hypot(box.size[0], box.size[1], box.size[2]) * 0.5)
  return {
    ...box,
    kind: 'sphere',
    radius: r3(rad),
  }
}

/** Return the world-space center of any GroupShape (used for dragging handles). */
export function shapeCenter(shape: GroupShape): [number, number, number] {
  if (shape.kind === 'prism' && shape.polygon_xz.length > 0) {
    let cx = 0
    let cz = 0
    for (const [x, z] of shape.polygon_xz) {
      cx += x
      cz += z
    }
    cx /= shape.polygon_xz.length
    cz /= shape.polygon_xz.length
    return [cx, (shape.y_min + shape.y_max) * 0.5, cz]
  }
  return shape.center
}

/** Translate any GroupShape by (dx, dy, dz). */
export function translateShape(shape: GroupShape, dx: number, dy: number, dz: number): GroupShape {
  if (shape.kind === 'prism') {
    return {
      ...shape,
      polygon_xz: shape.polygon_xz.map(([x, z]) => [r3(x + dx), r3(z + dz)] as [number, number]),
      y_min: r3(shape.y_min + dy),
      y_max: r3(shape.y_max + dy),
      center: [r3(shape.center[0] + dx), r3(shape.center[1] + dy), r3(shape.center[2] + dz)],
    }
  }
  return {
    ...shape,
    center: [r3(shape.center[0] + dx), r3(shape.center[1] + dy), r3(shape.center[2] + dz)],
  }
}
