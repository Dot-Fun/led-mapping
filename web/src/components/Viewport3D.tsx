import React, { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { Map3DResult, MappedLED3D, SolvedCameraPose, WLEDController } from '../types'
import type { AcousticOverlayProps } from '../acoustic'
import { AcousticOverlay, FieldPins, type AcousticDraw, type PlacePins, type ProjectedField } from './AcousticOverlay'
import { pointInPolygon2D } from '../utils/groupGeometry'
import './Viewport3D.css'

export interface PlaneEditorState {
  visible: boolean
  normal: [number, number, number]
  d_start: number
  d_end: number
  focusCenter?: [number, number, number]
  focusSpan?: number
}

export type CaptureToolMode = 'orbit' | 'paint_add' | 'paint_erase' | 'poly_add' | 'poly_erase'

export interface CaptureToolState {
  mode: CaptureToolMode
  radiusPx: number
  groupLedIds: Set<number>
  color: string
}

interface Props {
  acoustic?: AcousticOverlayProps
  projectedField?: ProjectedField
  paintHolding?: boolean
  controllers?: WLEDController[]
  sceneName?: string
  ledInspector?: React.ReactNode
  map3d: Map3DResult | null
  liveRgbRef: React.MutableRefObject<Uint8Array | null>
  subscribeLiveRgb: (fn: (rgb: Uint8Array) => void) => () => void
  selectedLedId: number | null
  onSelectLed: (led: MappedLED3D) => void
  selectedCameraViewId?: string | null
  onSelectCamera?: (cam: SolvedCameraPose) => void
  showCameras: boolean
  colorMode: 'live' | 'coverage' | 'controller'
  offlineControllerIds: Set<string>
  planeEditor?: PlaneEditorState | null
  onChangePlanes?: (patch: { d_start?: number; d_end?: number }) => void
  captureTool?: CaptureToolState | null
  onPaintLeds?: (mode: 'add' | 'erase', ids: number[]) => void
  nightMode?: boolean
  ledSize?: number
  onCanvasReady?: (canvas: HTMLCanvasElement | null) => void
}

// Warm-forward high-contrast palette anchored on dotfun vermilion & gold
const CTRL_PALETTE = [
  0xff3c00, // dotfun vermilion
  0xe9cf77, // dotfun gold
  0x34d399, // emerald
  0xfb7185, // coral rose
  0x38bdf8, // sky
  0xf59e0b, // amber
  0xa78bfa, // violet
  0x2dd4bf, // teal
  0xfffbed, // warm cream
]

function createLedSpriteTexture(): THREE.CanvasTexture {
  const size = 64
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!
  const cx = size / 2
  const grad = ctx.createRadialGradient(cx, cx, 0, cx, cx, cx)
  grad.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)')
  grad.addColorStop(0.45, 'rgba(255, 255, 255, 0.98)')
  grad.addColorStop(0.66, 'rgba(255, 255, 255, 0.36)')
  grad.addColorStop(0.88, 'rgba(255, 255, 255, 0.06)')
  grad.addColorStop(1.0, 'rgba(255, 255, 255, 0.0)')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, size, size)
  const tex = new THREE.CanvasTexture(canvas)
  tex.needsUpdate = true
  return tex
}

// Unmapped LEDs have no 3D position. Show the actual gaps in controller wiring order.
function PaintStrip({controllers, map}: {controllers: WLEDController[], map: Map3DResult | null}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const el = canvas.current!
    const ctx = el.getContext('2d')!
    const active = controllers.filter(c => c.selected && c.led_count > 0)
    const sources = new Map<string, Map<number, string>>()
    for (const led of map?.leds ?? []) {
      if (!sources.has(led.controller_id)) sources.set(led.controller_id, new Map())
      sources.get(led.controller_id)!.set(led.led_index, led.source)
    }
    const total = active.reduce((sum, c) => sum + c.led_count, 0)
    const draw = () => {
      el.width = Math.max(1, Math.round(el.clientWidth * devicePixelRatio))
      let offset = 0
      for (const c of active) {
        const end = Math.round((offset + c.led_count) * el.width / total)
        const start = Math.round(offset * el.width / total)
        const width = Math.max(1, end - start - 2)
        offset += c.led_count
        ctx.fillStyle = '#080706'
        ctx.fillRect(start, 0, width, el.height)
        if (c.bridge_only) continue
        const status = sources.get(c.id)
        // At small sizes a single red gap takes priority over adjacent blue pixels.
        for (const red of [false,true]) {
          ctx.fillStyle = red ? '#ff281c' : '#2462ff'
          for (let i = 0; i < c.led_count; i++) {
            const source = status?.get(i) ?? 'unmapped'
            if (source === (red ? 'unmapped' : 'interpolated')) {
              const x = Math.floor(i * width / c.led_count)
              ctx.fillRect(start + x, 0, Math.max(1, Math.floor((i+1)*width/c.led_count) - x), el.height)
            }
          }
        }
      }
    }
    const observer = new ResizeObserver(draw)
    observer.observe(el)
    return () => observer.disconnect()
  }, [controllers, map])
  return <div className="paint-strip" title="By controller in wiring order. Red is unmapped, blue is interpolated. Measured LEDs and bridges stay dark.">
    Wiring <canvas ref={canvas} height={10} role="img" aria-label="Paint output by controller and LED index" />
  </div>
}

export const Viewport3D: React.FC<Props> = React.memo(({
  acoustic,
  projectedField,
  paintHolding = false,
  controllers,
  sceneName,
  ledInspector,
  map3d,
  liveRgbRef,
  subscribeLiveRgb,
  selectedLedId,
  onSelectLed,
  selectedCameraViewId,
  onSelectCamera,
  showCameras,
  colorMode,
  offlineControllerIds,
  planeEditor,
  onChangePlanes,
  captureTool,
  onPaintLeds,
  nightMode = false,
  ledSize = 0.045,
  onCanvasReady,
}) => {
  const fieldDraw = useRef<AcousticDraw | null>(null)
  const editing = planeEditor?.visible || (captureTool && captureTool.mode !== 'orbit')
  const field = editing ? undefined : acoustic
  const placePins = useRef<PlacePins | null>(null)
  const viewAction = useRef<(factor?: number) => void>(() => {})
  const fitted = useRef(false)
  const inspector = useRef<HTMLDivElement>(null)
  const selection = useRef({onSelectLed, onSelectCamera})
  selection.current = {onSelectLed, onSelectCamera}
  const mountRef = useRef<HTMLDivElement | null>(null)
  const brushRingRef = useRef<HTMLDivElement | null>(null)
  const polySvgRef = useRef<SVGSVGElement | null>(null)
  const pointsRef = useRef<THREE.Points | null>(null)
  const camGroupRef = useRef<THREE.Group | null>(null)
  const planeGroupRef = useRef<THREE.Group | null>(null)
  const selectHaloRef = useRef<THREE.Mesh | null>(null)
  const visibleLedsRef = useRef<MappedLED3D[]>([])
  const sceneBoundsRef = useRef({
    center: new THREE.Vector3(0, 0, 0),
    span: 2.0,
    alongZ: false,
  })
  const sceneRef = useRef<THREE.Scene | null>(null)
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null)
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null)
  const spriteTexRef = useRef<THREE.CanvasTexture | null>(null)
  const selectedIdRef = useRef<number | null>(null)
  const offlineIdsRef = useRef<Set<string>>(offlineControllerIds)
  offlineIdsRef.current = offlineControllerIds
  const planeEditorRef = useRef<PlaneEditorState | null | undefined>(planeEditor)
  planeEditorRef.current = planeEditor
  const onChangePlanesRef = useRef(onChangePlanes)
  onChangePlanesRef.current = onChangePlanes
  const captureToolRef = useRef<CaptureToolState | null | undefined>(captureTool)
  captureToolRef.current = captureTool
  const onPaintLedsRef = useRef(onPaintLeds)
  onPaintLedsRef.current = onPaintLeds
  const requestRenderRef = useRef<() => void>(() => {})
  const warnedOobRef = useRef(false)
  const nightModeRef = useRef(nightMode)
  nightModeRef.current = nightMode
  const ledSizeRef = useRef(ledSize)
  ledSizeRef.current = ledSize
  const onCanvasReadyRef = useRef(onCanvasReady)
  onCanvasReadyRef.current = onCanvasReady
  const gridRef = useRef<THREE.GridHelper | null>(null)
  const axesRef = useRef<THREE.AxesHelper | null>(null)

  const polyScreenPtsRef = useRef<[number, number][]>([])
  const polyCursorRef = useRef<[number, number] | null>(null)
  const [polyCount, setPolyCount] = useState(0)

  const syncPolySvgRef = useRef<() => void>(() => {})
  const finishPolyRef = useRef<() => void>(() => {})
  const cancelPolyRef = useRef<() => void>(() => {})
  const undoPolyRef = useRef<() => void>(() => {})

  useEffect(() => {
    polyScreenPtsRef.current = []
    polyCursorRef.current = null
    setPolyCount(0)
    syncPolySvgRef.current()
  }, [captureTool?.mode])

  useEffect(() => {
    selectedIdRef.current = selectedLedId
    requestRenderRef.current()
  }, [selectedLedId])

  useEffect(() => {
    const mode = captureTool?.mode
    if (mode !== 'poly_add' && mode !== 'poly_erase') return
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Enter') {
        ev.preventDefault()
        finishPolyRef.current()
      } else if (ev.key === 'Escape') {
        ev.preventDefault()
        cancelPolyRef.current()
      } else if (ev.key === 'Backspace') {
        ev.preventDefault()
        undoPolyRef.current()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [captureTool?.mode])

  useEffect(() => {
    const el = mountRef.current
    if (!el) return

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x0d0b0a)
    sceneRef.current = scene

    const camera = new THREE.PerspectiveCamera(55, el.clientWidth / Math.max(1, el.clientHeight), 0.01, 200)
    camera.position.set(2.5, 1.8, 3.2)
    cameraRef.current = camera

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'low-power' })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5))
    renderer.setSize(el.clientWidth, el.clientHeight)
    el.appendChild(renderer.domElement)
    rendererRef.current = renderer
    onCanvasReadyRef.current?.(renderer.domElement)

    const spriteTex = createLedSpriteTexture()
    spriteTexRef.current = spriteTex

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    let followResize = true
    viewAction.current = factor => {
      if (factor) {
        followResize = false
        camera.position.sub(controls.target).multiplyScalar(factor).add(controls.target)
      } else {
        followResize = true
        const {center, alongZ, span} = sceneBoundsRef.current
        const eye = (alongZ ? new THREE.Vector3(1,.44,.24) : new THREE.Vector3(.24,.44,1)).normalize()
        const right = new THREE.Vector3().crossVectors(camera.up, eye).normalize()
        const up = new THREE.Vector3().crossVectors(eye, right)
        const ySlope = Math.tan(camera.fov * Math.PI / 360) * .75
        const xSlope = ySlope * camera.aspect * 1.12
        const p = new THREE.Vector3()
        let distance = span * .35
        // Fit the actual point cloud into the frustum, leaving space for the stage tools.
        for (const l of visibleLedsRef.current) {
          p.set(l.x,l.y,l.z).sub(center)
          const reach = Math.max(Math.abs(p.dot(right)) / xSlope, Math.abs(p.dot(up)) / ySlope)
          distance = Math.max(distance, p.dot(eye) + reach + ledSizeRef.current)
        }
        controls.target.copy(center)
        camera.position.copy(center).addScaledVector(eye, distance)
        camera.far = Math.max(200, distance + 5*span)
        camera.updateProjectionMatrix()
      }
      controls.update()
      requestRenderRef.current()
    }

    const grid = new THREE.GridHelper(6, 24, 0x2f2621, 0x1a1513)
    grid.position.y = -1.2
    grid.visible = !nightModeRef.current
    scene.add(grid)
    gridRef.current = grid

    const axes = new THREE.AxesHelper(0.55)
    axes.visible = !nightModeRef.current
    scene.add(axes)
    axesRef.current = axes

    const camGroup = new THREE.Group()
    scene.add(camGroup)
    camGroupRef.current = camGroup

    // Interactive Parallel Planes (Start/Ceiling = Ice Cyan, End/Floor = Warm Coral)
    const planeGroup = new THREE.Group()
    planeGroup.visible = false
    scene.add(planeGroup)
    planeGroupRef.current = planeGroup

    const makePlaneRig = (colorHex: number, role: 'start' | 'end') => {
      const rig = new THREE.Group()
      rig.userData.planeRole = role
      const quadGeo = new THREE.PlaneGeometry(1, 1)
      const quadMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.16,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
      const quad = new THREE.Mesh(quadGeo, quadMat)
      quad.userData.planeRole = role
      rig.add(quad)

      const borderGeo = new THREE.EdgesGeometry(quadGeo)
      const borderMat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.92 })
      const border = new THREE.LineSegments(borderGeo, borderMat)
      border.userData.planeRole = role
      rig.add(border)

      const crossPts = [
        new THREE.Vector3(-0.5, 0, 0), new THREE.Vector3(0.5, 0, 0),
        new THREE.Vector3(0, -0.5, 0), new THREE.Vector3(0, 0.5, 0),
      ]
      const crossGeo = new THREE.BufferGeometry().setFromPoints(crossPts)
      const crossMat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.42 })
      const cross = new THREE.LineSegments(crossGeo, crossMat)
      cross.userData.planeRole = role
      rig.add(cross)

      const orbGeo = new THREE.SphereGeometry(0.055, 16, 16)
      const orbMat = new THREE.MeshBasicMaterial({ color: colorHex })
      const orb = new THREE.Mesh(orbGeo, orbMat)
      orb.userData.planeRole = role
      rig.add(orb)

      return rig
    }

    const planeRigA = makePlaneRig(0x38bdf8, 'start')
    const planeRigB = makePlaneRig(0xff6b35, 'end')
    const dirArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, -1, 0),
      new THREE.Vector3(0, 0, 0),
      0.35,
      0x38bdf8,
      0.09,
      0.055
    )
    planeGroup.add(planeRigA)
    planeGroup.add(planeRigB)
    planeGroup.add(dirArrow)
    planeGroup.userData.sync = (pe: PlaneEditorState | null | undefined) => {
      if (!pe || !pe.visible) {
        planeGroup.visible = false
        return
      }
      planeGroup.visible = true
      const n = new THREE.Vector3(...pe.normal)
      if (n.lengthSq() < 1e-8) n.set(0, -1, 0)
      n.normalize()
      const center = pe.focusCenter
        ? new THREE.Vector3(...pe.focusCenter)
        : sceneBoundsRef.current.center
      const span = pe.focusSpan ?? sceneBoundsRef.current.span
      const size = Math.max(0.55, span * 1.15)
      const cDotN = center.dot(n)
      const posA = center.clone().addScaledVector(n, pe.d_start - cDotN)
      const posB = center.clone().addScaledVector(n, pe.d_end - cDotN)
      const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), n)

      planeRigA.position.copy(posA)
      planeRigA.quaternion.copy(quat)
      planeRigA.children.forEach((ch, idx) => {
        if (idx < 3) ch.scale.set(size, size, 1)
      })

      planeRigB.position.copy(posB)
      planeRigB.quaternion.copy(quat)
      planeRigB.children.forEach((ch, idx) => {
        if (idx < 3) ch.scale.set(size, size, 1)
      })

      const gap = Math.max(0.12, pe.d_end - pe.d_start)
      dirArrow.position.copy(posA)
      dirArrow.setDirection(n)
      dirArrow.setLength(Math.min(gap * 0.85, Math.max(0.25, gap)), 0.09, 0.055)
    }

    const haloGeo = new THREE.RingGeometry(0.032, 0.048, 28)
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0xff3c00,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
      depthTest: false,
    })
    const halo = new THREE.Mesh(haloGeo, haloMat)
    halo.visible = false
    scene.add(halo)
    selectHaloRef.current = halo

    const raycaster = new THREE.Raycaster()
    raycaster.params.Points.threshold = 0.08
    const pointer = new THREE.Vector2()
    const projVec = new THREE.Vector3()

    const syncPolySvg = () => {
      const svg = polySvgRef.current
      if (!svg) return
      const ct = captureToolRef.current
      const mode = ct?.mode
      if (mode !== 'poly_add' && mode !== 'poly_erase') {
        svg.innerHTML = ''
        return
      }
      const color = mode === 'poly_erase' ? '#f87171' : ct?.color || '#38bdf8'
      const screenPts = polyScreenPtsRef.current
      const cur = polyCursorRef.current
      if (screenPts.length === 0 && !cur) {
        svg.innerHTML = ''
        return
      }
      const parts: string[] = []
      if (screenPts.length >= 2) {
        const ptsAttr = screenPts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ')
        parts.push(
          `<polygon points="${ptsAttr}" fill="${color}" fill-opacity="0.16" stroke="${color}" stroke-width="2" stroke-linejoin="round" />`
        )
      }
      if (screenPts.length >= 1 && cur) {
        const last = screenPts[screenPts.length - 1]
        parts.push(
          `<line x1="${last[0].toFixed(1)}" y1="${last[1].toFixed(1)}" x2="${cur[0].toFixed(1)}" y2="${cur[1].toFixed(1)}" stroke="${color}" stroke-width="1.8" stroke-dasharray="5 4" />`
        )
        if (screenPts.length >= 3) {
          const first = screenPts[0]
          if (Math.hypot(cur[0] - first[0], cur[1] - first[1]) <= 16) {
            parts.push(
              `<circle cx="${first[0].toFixed(1)}" cy="${first[1].toFixed(1)}" r="10" fill="${color}" fill-opacity="0.28" stroke="#ffffff" stroke-width="2" />`
            )
          }
        }
      }
      screenPts.forEach(([x, y], idx) => {
        const r = idx === 0 ? 5.5 : 4
        const fill = idx === 0 ? '#ffffff' : color
        parts.push(
          `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${color}" stroke-width="2" />`
        )
      })
      svg.innerHTML = parts.join('')
    }
    syncPolySvgRef.current = syncPolySvg

    let raf = 0
    let dampFrames = 0
    let dragging = false
    const clock = new THREE.Clock()
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
    let pinsDirty = true
    let placed: PlacePins | null = null

    const scheduleFrame = () => {
      if (raf === 0) {
        raf = requestAnimationFrame(renderTick)
      }
    }

    const renderTick = () => {
      raf = 0
      if (fieldDraw.current) {
        fieldDraw.current(renderer)
        return
      }
      controls.update()
      const haloActive = Boolean(selectHaloRef.current && selectHaloRef.current.visible)
      if (haloActive && selectHaloRef.current && cameraRef.current) {
        const t = clock.getElapsedTime()
        const pulse = reducedMotion.matches ? 1 : 1.0 + 0.28 * Math.sin(t * 6.5)
        selectHaloRef.current.scale.setScalar(pulse)
        selectHaloRef.current.quaternion.copy(cameraRef.current.quaternion)
      }
      renderer.render(scene, camera)
      if (placePins.current && (pinsDirty || placed !== placePins.current)) {
        placePins.current(camera, el.clientWidth, el.clientHeight)
        placed = placePins.current
        pinsDirty = false
      }
      if (inspector.current && haloActive) {
        const card = inspector.current
        projVec.copy(halo.position).project(camera)
        const x = (1 + projVec.x) * el.clientWidth / 2
        const y = (1 - projVec.y) * el.clientHeight / 2
        const u = x + 26 + card.offsetWidth <= el.clientWidth ? x + 16 : x - card.offsetWidth - 16
        const v = y - card.offsetHeight / 2
        const clamp = (n: number, size: number, margin: number) => Math.max(margin, Math.min(size-margin, n))
        card.style.transform = `translate(${clamp(u, el.clientWidth - card.offsetWidth, 10)}px, ${clamp(v, el.clientHeight - card.offsetHeight, 55)}px)`
      }
      if (dragging || dampFrames > 0 || (haloActive && !reducedMotion.matches)) {
        if (!dragging && dampFrames > 0) dampFrames -= 1
        scheduleFrame()
      }
    }

    requestRenderRef.current = scheduleFrame

    const onControlStart = () => {
      followResize = false
      dragging = true
      dampFrames = 30
      scheduleFrame()
    }
    const onControlChange = () => {
      pinsDirty = true
      dampFrames = Math.max(dampFrames, 24)
      scheduleFrame()
    }
    const onControlEnd = () => {
      dragging = false
      dampFrames = 36
      scheduleFrame()
    }
    controls.addEventListener('start', onControlStart)
    controls.addEventListener('change', onControlChange)
    controls.addEventListener('end', onControlEnd)

    let downX = 0
    let downY = 0
    let dragPlaneRole: 'start' | 'end' | null = null
    let dragPlaneStartD = 0
    const dragHitPoint = new THREE.Vector3()
    const dragNormal = new THREE.Vector3(0, -1, 0)
    const dragVirtualPlane = new THREE.Plane()
    const dragCurPt = new THREE.Vector3()
    let suppressNextClick = false
    let paintingStroke = false

    const applyBrushAt = (clientX: number, clientY: number) => {
      const ct = captureToolRef.current
      const cb = onPaintLedsRef.current
      const cam = cameraRef.current
      if (!ct || (ct.mode !== 'paint_add' && ct.mode !== 'paint_erase') || !cb || !cam) return
      const rect = renderer.domElement.getBoundingClientRect()
      const cx = clientX - rect.left
      const cy = clientY - rect.top
      const r2 = ct.radiusPx * ct.radiusPx
      const mapped = visibleLedsRef.current
      const hitIds: number[] = []
      for (let i = 0; i < mapped.length; i++) {
        const led = mapped[i]
        projVec.set(led.x, led.y, led.z).project(cam)
        if (projVec.z < -1 || projVec.z > 1) continue
        const sx = (projVec.x * 0.5 + 0.5) * rect.width
        const sy = (-projVec.y * 0.5 + 0.5) * rect.height
        const dx = sx - cx
        const dy = sy - cy
        if (dx * dx + dy * dy <= r2) {
          hitIds.push(led.global_id)
        }
      }
      if (hitIds.length > 0) {
        cb(ct.mode === 'paint_erase' ? 'erase' : 'add', hitIds)
      }
    }

    const finishPolygon = () => {
      const ct = captureToolRef.current
      if (!ct || (ct.mode !== 'poly_add' && ct.mode !== 'poly_erase')) return
      const poly = polyScreenPtsRef.current
      const cb = onPaintLedsRef.current
      const cam = cameraRef.current
      if (poly.length >= 3 && cb && cam) {
        const rect = renderer.domElement.getBoundingClientRect()
        const mapped = visibleLedsRef.current
        const hitIds: number[] = []
        for (let i = 0; i < mapped.length; i++) {
          const led = mapped[i]
          projVec.set(led.x, led.y, led.z).project(cam)
          if (projVec.z < -1 || projVec.z > 1) continue
          const sx = (projVec.x * 0.5 + 0.5) * rect.width
          const sy = (-projVec.y * 0.5 + 0.5) * rect.height
          if (pointInPolygon2D(sx, sy, poly)) {
            hitIds.push(led.global_id)
          }
        }
        if (hitIds.length > 0) {
          cb(ct.mode === 'poly_erase' ? 'erase' : 'add', hitIds)
        }
      }
      polyScreenPtsRef.current = []
      polyCursorRef.current = null
      setPolyCount(0)
      syncPolySvg()
    }
    finishPolyRef.current = finishPolygon

    const cancelPolygon = () => {
      polyScreenPtsRef.current = []
      polyCursorRef.current = null
      setPolyCount(0)
      syncPolySvg()
    }
    cancelPolyRef.current = cancelPolygon

    const undoPolygon = () => {
      polyScreenPtsRef.current = polyScreenPtsRef.current.slice(0, -1)
      setPolyCount(polyScreenPtsRef.current.length)
      syncPolySvg()
    }
    undoPolyRef.current = undoPolygon

    const updateBrushRing = (ev: PointerEvent | null) => {
      const ring = brushRingRef.current
      const ct = captureToolRef.current
      const isBrush = ct?.mode === 'paint_add' || ct?.mode === 'paint_erase'
      if (!ring) return
      if (!ev || !isBrush || !ct) {
        ring.style.display = 'none'
        return
      }
      const rect = renderer.domElement.getBoundingClientRect()
      const d = ct.radiusPx * 2
      ring.style.display = 'block'
      ring.style.width = `${d}px`
      ring.style.height = `${d}px`
      ring.style.left = `${ev.clientX - rect.left - ct.radiusPx}px`
      ring.style.top = `${ev.clientY - rect.top - ct.radiusPx}px`
      ring.style.borderColor = ct.mode === 'paint_erase' ? '#f87171' : ct.color
      ring.style.background = ct.mode === 'paint_erase' ? 'rgba(248,113,113,0.12)' : 'rgba(56,189,248,0.10)'
    }

    const setPointerFromEvent = (ev: PointerEvent | MouseEvent) => {
      const rect = renderer.domElement.getBoundingClientRect()
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1
    }

    const hitTestPlanes = (): { role: 'start' | 'end'; point: THREE.Vector3 } | null => {
      if (!planeGroup.visible || !cameraRef.current) return null
      raycaster.setFromCamera(pointer, cameraRef.current)
      const hits = raycaster.intersectObjects([planeRigA, planeRigB], true)
      for (const h of hits) {
        const role = h.object.userData?.planeRole as 'start' | 'end' | undefined
        if (role === 'start' || role === 'end') {
          return { role, point: h.point.clone() }
        }
      }
      return null
    }

    const handlePointerDown = (ev: PointerEvent) => {
      downX = ev.clientX
      downY = ev.clientY
      setPointerFromEvent(ev)
      const ct = captureToolRef.current

      if ((ct?.mode === 'paint_add' || ct?.mode === 'paint_erase') && ev.button === 0) {
        paintingStroke = true
        controls.enabled = false
        suppressNextClick = true
        updateBrushRing(ev)
        applyBrushAt(ev.clientX, ev.clientY)
        try {
          renderer.domElement.setPointerCapture(ev.pointerId)
        } catch {
          // ignore
        }
        ev.stopPropagation()
        return
      }

      if ((ct?.mode === 'poly_add' || ct?.mode === 'poly_erase') && ev.button === 0) {
        const rect = renderer.domElement.getBoundingClientRect()
        const sx = ev.clientX - rect.left
        const sy = ev.clientY - rect.top
        suppressNextClick = true
        controls.enabled = false
        setTimeout(() => {
          controls.enabled = true
        }, 0)

        const existing = polyScreenPtsRef.current
        if (existing.length >= 3) {
          const [fSx, fSy] = existing[0]
          if (Math.hypot(sx - fSx, sy - fSy) <= 16) {
            finishPolygon()
            ev.stopPropagation()
            return
          }
        }
        polyScreenPtsRef.current = [...existing, [sx, sy]]
        setPolyCount(polyScreenPtsRef.current.length)
        syncPolySvg()
        ev.stopPropagation()
        return
      }

      const pe = planeEditorRef.current
      if (pe?.visible && ev.button === 0) {
        const hit = hitTestPlanes()
        if (hit && cameraRef.current) {
          dragPlaneRole = hit.role
          dragPlaneStartD = hit.role === 'start' ? pe.d_start : pe.d_end
          dragHitPoint.copy(hit.point)
          dragNormal.set(...pe.normal)
          if (dragNormal.lengthSq() < 1e-8) dragNormal.set(0, -1, 0)
          dragNormal.normalize()
          const camDir = new THREE.Vector3()
          cameraRef.current.getWorldDirection(camDir)
          const side = new THREE.Vector3().crossVectors(camDir, dragNormal)
          if (side.lengthSq() < 1e-6) side.set(1, 0, 0)
          const vNorm = new THREE.Vector3().crossVectors(dragNormal, side).normalize()
          dragVirtualPlane.setFromNormalAndCoplanarPoint(vNorm, dragHitPoint)
          controls.enabled = false
          suppressNextClick = true
          renderer.domElement.style.cursor = 'grabbing'
          try {
            renderer.domElement.setPointerCapture(ev.pointerId)
          } catch {
            // ignore
          }
          ev.stopPropagation()
          return
        }
      }
    }

    const handleDoubleClick = (ev: MouseEvent) => {
      const mode = captureToolRef.current?.mode
      if (mode === 'poly_add' || mode === 'poly_erase') {
        ev.preventDefault()
        ev.stopPropagation()
        if (polyScreenPtsRef.current.length > 3) {
          const arr = polyScreenPtsRef.current
          const a = arr[arr.length - 1]
          const b = arr[arr.length - 2]
          if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 6) arr.pop()
        }
        finishPolygon()
      }
    }

    const handlePointerMove = (ev: PointerEvent) => {
      setPointerFromEvent(ev)
      const ct = captureToolRef.current
      if (ct?.mode === 'paint_add' || ct?.mode === 'paint_erase') {
        updateBrushRing(ev)
        renderer.domElement.style.cursor = 'crosshair'
        if (paintingStroke) {
          applyBrushAt(ev.clientX, ev.clientY)
        }
        return
      }
      updateBrushRing(null)

      if (ct?.mode === 'poly_add' || ct?.mode === 'poly_erase') {
        const rect = renderer.domElement.getBoundingClientRect()
        polyCursorRef.current = [ev.clientX - rect.left, ev.clientY - rect.top]
        renderer.domElement.style.cursor = 'crosshair'
        syncPolySvg()
        return
      }

      if (dragPlaneRole && cameraRef.current) {
        raycaster.setFromCamera(pointer, cameraRef.current)
        if (raycaster.ray.intersectPlane(dragVirtualPlane, dragCurPt)) {
          const delta = dragCurPt.clone().sub(dragHitPoint).dot(dragNormal)
          const pe = planeEditorRef.current
          if (pe) {
            const minGap = 0.04
            let nextStart = pe.d_start
            let nextEnd = pe.d_end
            if (dragPlaneRole === 'start') {
              nextStart = Math.min(pe.d_end - minGap, dragPlaneStartD + delta)
              planeGroup.userData.sync({ ...pe, d_start: nextStart })
              onChangePlanesRef.current?.({ d_start: Math.round(nextStart * 1000) / 1000 })
            } else {
              nextEnd = Math.max(pe.d_start + minGap, dragPlaneStartD + delta)
              planeGroup.userData.sync({ ...pe, d_end: nextEnd })
              onChangePlanesRef.current?.({ d_end: Math.round(nextEnd * 1000) / 1000 })
            }
            scheduleFrame()
          }
        }
        return
      }

      if (planeGroup.visible && hitTestPlanes()) {
        renderer.domElement.style.cursor = 'ns-resize'
      } else if (renderer.domElement.style.cursor) {
        renderer.domElement.style.cursor = ''
      }
    }

    const handlePointerUp = (ev: PointerEvent) => {
      if (paintingStroke) {
        paintingStroke = false
        controls.enabled = true
        try {
          renderer.domElement.releasePointerCapture(ev.pointerId)
        } catch {
          // ignore
        }
        return
      }
      if (dragPlaneRole) {
        dragPlaneRole = null
        controls.enabled = true
        renderer.domElement.style.cursor = ''
        try {
          renderer.domElement.releasePointerCapture(ev.pointerId)
        } catch {
          // ignore
        }
        scheduleFrame()
      }
    }

    const handlePointerLeave = () => {
      updateBrushRing(null)
      polyCursorRef.current = null
      syncPolySvg()
    }

    const handleClick = (ev: MouseEvent) => {
      if (suppressNextClick) {
        suppressNextClick = false
        return
      }
      if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 6) return
      if (!cameraRef.current) return
      setPointerFromEvent(ev)
      raycaster.setFromCamera(pointer, cameraRef.current)

      if (camGroupRef.current && camGroupRef.current.children.length > 0 && selection.current.onSelectCamera) {
        const camHits = raycaster.intersectObjects(camGroupRef.current.children, true)
        for (const h of camHits) {
          let cur: THREE.Object3D | null = h.object
          while (cur) {
            if (cur.userData?.solvedCamera) {
              selection.current.onSelectCamera(cur.userData.solvedCamera as SolvedCameraPose)
              return
            }
            cur = cur.parent
          }
        }
      }

      if (!pointsRef.current) return
      const hits = raycaster.intersectObject(pointsRef.current)
      if (hits.length > 0 && hits[0].index !== undefined) {
        const led = visibleLedsRef.current[hits[0].index]
        if (led) selection.current.onSelectLed(led)
      }
    }

    renderer.domElement.addEventListener('pointerdown', handlePointerDown)
    renderer.domElement.addEventListener('pointermove', handlePointerMove)
    renderer.domElement.addEventListener('pointerup', handlePointerUp)
    renderer.domElement.addEventListener('pointercancel', handlePointerUp)
    renderer.domElement.addEventListener('pointerleave', handlePointerLeave)
    renderer.domElement.addEventListener('click', handleClick)
    renderer.domElement.addEventListener('dblclick', handleDoubleClick)

    scheduleFrame()

    const ro = new ResizeObserver(() => {
      if (!el) return
      const w = Math.max(1, el.clientWidth)
      const h = Math.max(1, el.clientHeight)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
      pinsDirty = true
      if (followResize && fitted.current) viewAction.current()
      scheduleFrame()
    })
    ro.observe(el)

    return () => {
      if (raf !== 0) cancelAnimationFrame(raf)
      requestRenderRef.current = () => {}
      controls.removeEventListener('start', onControlStart)
      controls.removeEventListener('change', onControlChange)
      controls.removeEventListener('end', onControlEnd)
      ro.disconnect()
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown)
      renderer.domElement.removeEventListener('pointermove', handlePointerMove)
      renderer.domElement.removeEventListener('pointerup', handlePointerUp)
      renderer.domElement.removeEventListener('pointercancel', handlePointerUp)
      renderer.domElement.removeEventListener('pointerleave', handlePointerLeave)
      renderer.domElement.removeEventListener('click', handleClick)
      renderer.domElement.removeEventListener('dblclick', handleDoubleClick)
      spriteTex.dispose()
      haloGeo.dispose()
      haloMat.dispose()
      controls.dispose()
      onCanvasReadyRef.current?.(null)
      renderer.dispose()
      el.removeChild(renderer.domElement)
    }
  }, [])

  useEffect(() => {
    fitted.current = false
  }, [sceneName])

  // Rebuild LED points + camera frustums when map3d changes
  useEffect(() => {
    const scene = sceneRef.current
    const camGroup = camGroupRef.current
    if (!scene || !camGroup) return

    if (pointsRef.current) {
      scene.remove(pointsRef.current)
      pointsRef.current.geometry.dispose()
      ;(pointsRef.current.material as THREE.Material).dispose()
      pointsRef.current = null
    }
    while (camGroup.children.length > 0) {
      const ch = camGroup.children.pop()!
      ch.traverse((obj) => {
        const mesh = obj as THREE.Mesh
        if (mesh.geometry) mesh.geometry.dispose()
        if (mesh.material) {
          if (Array.isArray(mesh.material)) mesh.material.forEach((m) => m.dispose())
          else mesh.material.dispose()
        }
      })
      camGroup.remove(ch)
    }

    if (!map3d) {
      visibleLedsRef.current = []
      fitted.current = false
      requestRenderRef.current()
      return
    }

    const mapped = map3d.leds.filter((l) => l.source !== 'unmapped')
    visibleLedsRef.current = mapped

    if (mapped.length > 0) {
      let minX = Infinity, minY = Infinity, minZ = Infinity
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity
      for (const l of mapped) {
        if (l.x < minX) minX = l.x
        if (l.y < minY) minY = l.y
        if (l.z < minZ) minZ = l.z
        if (l.x > maxX) maxX = l.x
        if (l.y > maxY) maxY = l.y
        if (l.z > maxZ) maxZ = l.z
      }
      sceneBoundsRef.current = {
        center: new THREE.Vector3((minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5),
        span: Math.max(0.6, maxX - minX, maxY - minY, maxZ - minZ),
        alongZ: maxZ - minZ > maxX - minX,
      }
      if (gridRef.current) {
        const {center, span} = sceneBoundsRef.current
        gridRef.current.position.set(center.x, minY - span * .05, center.z)
        gridRef.current.scale.setScalar(span * .55)
      }
      if (!fitted.current) {
        viewAction.current()
        fitted.current = true
      }
    }
    planeGroupRef.current?.userData.sync?.(planeEditorRef.current)

    const positions = new Float32Array(mapped.length * 3)
    const colors = new Float32Array(mapped.length * 3)
    mapped.forEach((led, idx) => {
      positions[idx * 3] = led.x
      positions[idx * 3 + 1] = led.y
      positions[idx * 3 + 2] = led.z
      colors[idx * 3] = 1.0
      colors[idx * 3 + 1] = 0.82
      colors[idx * 3 + 2] = 0.45
    })

    const geom = new THREE.BufferGeometry()
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3))

    const mat = new THREE.PointsMaterial({
      size: ledSizeRef.current,
      map: spriteTexRef.current ?? undefined,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: true,
      alphaTest: 0.01,
      depthWrite: false,
    })
    const pts = new THREE.Points(geom, mat)
    scene.add(pts)
    pointsRef.current = pts

    if (showCameras) {
      for (const cam of map3d.cameras) {
        const isSel = cam.view_id === selectedCameraViewId
        const origin = new THREE.Vector3(...cam.position)
        const dir = new THREE.Vector3(...cam.look_dir).normalize()
        const arrowColor = isSel ? 0x38bdf8 : 0xff3c00
        const arrow = new THREE.ArrowHelper(dir, origin, isSel ? 0.42 : 0.32, arrowColor, 0.08, 0.05)
        arrow.userData.solvedCamera = cam
        camGroup.add(arrow)
        const dot = new THREE.Mesh(
          new THREE.SphereGeometry(isSel ? 0.04 : 0.028, 14, 14),
          new THREE.MeshBasicMaterial({ color: isSel ? 0x38bdf8 : 0xe9cf77 })
        )
        dot.position.copy(origin)
        dot.userData.solvedCamera = cam
        camGroup.add(dot)
      }
    }
    requestRenderRef.current()
  }, [map3d, showCameras, selectedCameraViewId, sceneName])

  // Fast in-place WebGL color-buffer updater (zero React re-renders during live playback!)
  const applyLiveRgbDirect = useRef<(rgb: Uint8Array) => void>(() => {})
  applyLiveRgbDirect.current = (rgb: Uint8Array) => {
    const pts = pointsRef.current
    if (!pts || colorMode !== 'live' || fieldDraw.current || paintHolding) return
    if (captureToolRef.current && captureToolRef.current.mode !== 'orbit') return
    const colAttr = pts.geometry.getAttribute('color') as THREE.BufferAttribute
    const arr = colAttr.array as Float32Array
    const mapped = visibleLedsRef.current
    const selId = selectedIdRef.current
    const offlineIds = offlineIdsRef.current
    const nBytes = rgb.length
    for (let i = 0; i < mapped.length; i++) {
      const led = mapped[i]
      const gid = led.global_id
      const dst = i * 3
      if (selId === gid) {
        arr[dst] = 1.0
        arr[dst + 1] = 0.98
        arr[dst + 2] = 0.93
        continue
      }
      if (offlineIds.has(led.controller_id)) {
        arr[dst] = 1.0
        arr[dst + 1] = 0.14
        arr[dst + 2] = 0.14
        continue
      }
      const src = gid * 3
      if (src + 2 < nBytes) {
        const r = rgb[src] / 255
        const g = rgb[src + 1] / 255
        const b = rgb[src + 2] / 255
        if (nightModeRef.current) {
          arr[dst] = r > 0.02 ? r : 0.02
          arr[dst + 1] = g > 0.02 ? g : 0.02
          arr[dst + 2] = b > 0.025 ? b : 0.025
        } else {
          arr[dst] = r > 0.14 ? r : 0.14
          arr[dst + 1] = g > 0.11 ? g : 0.11
          arr[dst + 2] = b > 0.09 ? b : 0.09
        }
      }
    }
    colAttr.needsUpdate = true
    requestRenderRef.current()
  }

  useEffect(() => {
    if (colorMode !== 'live') return
    return subscribeLiveRgb((rgb) => {
      applyLiveRgbDirect.current(rgb)
    })
  }, [colorMode, subscribeLiveRgb])

  // Update LED colors on mode / map / selection / group-edit highlight change
  useEffect(() => {
    const pts = pointsRef.current
    const halo = selectHaloRef.current
    if (!pts || !map3d) {
      if (halo) halo.visible = false
      return
    }
    const colAttr = pts.geometry.getAttribute('color') as THREE.BufferAttribute
    const mapped = visibleLedsRef.current
    const ctrlIndex = new Map<string, number>()
    let nextIdx = 0
    const tmpColor = new THREE.Color()
    let foundSelected = false
    const liveRgb = liveRgbRef.current

    const captureActive = Boolean(captureTool && captureTool.mode !== 'orbit')
    const captureColor = new THREE.Color(captureTool?.color || '#38bdf8')
    const dark = new Set(controllers?.filter(c => c.bridge_only || !c.selected).map(c => c.id))

    for (let i = 0; i < mapped.length; i++) {
      const led = mapped[i]
      if (paintHolding) {
        const blue = !dark.has(led.controller_id) && led.source === 'interpolated'
        colAttr.setXYZ(i, 0, blue ? .055 : 0, blue ? 1 : 0)
        continue
      }
      if (captureActive && captureTool) {
        if (captureTool.groupLedIds.has(led.global_id)) {
          colAttr.setXYZ(i, captureColor.r, captureColor.g, captureColor.b)
        } else if (offlineControllerIds.has(led.controller_id)) {
          colAttr.setXYZ(i, 0.55, 0.08, 0.08)
        } else {
          colAttr.setXYZ(i, 0.16, 0.14, 0.13)
        }
        continue
      }
      if (selectedLedId === led.global_id) {
        colAttr.setXYZ(i, 1.0, 0.98, 0.93)
        if (halo) {
          halo.position.set(led.x, led.y, led.z)
          halo.visible = true
        }
        foundSelected = true
        continue
      }
      if (offlineControllerIds.has(led.controller_id)) {
        colAttr.setXYZ(i, 1.0, 0.14, 0.14)
        continue
      }
      if (colorMode === 'live' && liveRgb) {
        if (led.global_id * 3 + 2 < liveRgb.length) {
          const r = liveRgb[led.global_id * 3] / 255
          const g = liveRgb[led.global_id * 3 + 1] / 255
          const b = liveRgb[led.global_id * 3 + 2] / 255
          if (nightMode) {
            colAttr.setXYZ(i, Math.max(r, 0.02), Math.max(g, 0.02), Math.max(b, 0.025))
          } else {
            colAttr.setXYZ(i, Math.max(r, 0.14), Math.max(g, 0.11), Math.max(b, 0.09))
          }
        } else {
          colAttr.setXYZ(i, 0.18, 0.18, 0.22)
          if (!warnedOobRef.current) {
            warnedOobRef.current = true
            console.warn(
              `[Viewport3D] Live RGB buffer length (${liveRgb.length}) is smaller than LED global_id=${led.global_id} offset (${led.global_id * 3 + 2}); rendering out-of-bounds LEDs dim gray.`
            )
          }
        }
      } else if (colorMode === 'coverage') {
        if (led.source === 'measured') {
          colAttr.setXYZ(i, 0.18, 0.9, 0.48)
        } else {
          colAttr.setXYZ(i, 0.18, 0.56, 1.0)
        }
      } else {
        if (!ctrlIndex.has(led.controller_id)) {
          ctrlIndex.set(led.controller_id, nextIdx++)
        }
        const hex = CTRL_PALETTE[ctrlIndex.get(led.controller_id)! % CTRL_PALETTE.length]
        tmpColor.setHex(hex)
        colAttr.setXYZ(i, tmpColor.r, tmpColor.g, tmpColor.b)
      }
    }
    if (halo && !foundSelected) {
      halo.visible = false
    }
    colAttr.needsUpdate = true
    requestRenderRef.current()
  }, [liveRgbRef, map3d, colorMode, selectedLedId, offlineControllerIds, captureTool, nightMode,
    !!field, paintHolding, controllers, showCameras, selectedCameraViewId, sceneName])

  useEffect(() => {
    const scene = sceneRef.current
    if (scene) {
      scene.background = new THREE.Color(nightMode ? 0x030305 : 0x0d0b0a)
    }
    if (gridRef.current) gridRef.current.visible = !nightMode
    if (axesRef.current) axesRef.current.visible = !nightMode
    requestRenderRef.current()
  }, [nightMode])

  useEffect(() => {
    const pts = pointsRef.current
    if (pts) {
      const mat = pts.material as THREE.PointsMaterial
      mat.size = ledSize
      mat.needsUpdate = true
      requestRenderRef.current()
    }
  }, [ledSize])

  useEffect(() => {
    planeGroupRef.current?.userData.sync?.(planeEditor)
    requestRenderRef.current()
  }, [planeEditor])

  const polyActive = captureTool?.mode === 'poly_add' || captureTool?.mode === 'poly_erase'

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', overflow: 'hidden' }}>
      <div ref={mountRef} style={{ width: '100%', height: '100%' }} />

      {!field && !editing && projectedField && map3d && <FieldPins field={projectedField} leds={map3d.leds}
        paint={paintHolding} place={placePins} requestRender={requestRenderRef} />}
      {!field && paintHolding && controllers && <PaintStrip controllers={controllers} map={map3d}/>}
      {!field && !editing && !paintHolding && ledInspector && (
        <div className="viewport-inspector" ref={inspector}>{ledInspector}</div>
      )}
      {!field && map3d && <div className="viewport-tools" role="group" aria-label="3D view">
        {([['Zoom out',1.25,'M5 12h14'],['Zoom in',.8,'M5 12h14M12 5v14'],
          ['Reset view',undefined,'M12 2 3 7v10l9 5 9-5V7ZM3 7l9 5 9-5m-9 5v10']] as const).map(([label,factor,path]) =>
          <button key={label} type="button" title={label} aria-label={label} onClick={() => viewAction.current(factor)}>
            <svg width="17" height="17" aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.7"
              strokeLinecap="round" strokeLinejoin="round" fill="none"><path d={path}/></svg>
          </button>
        )}
      </div>}

      {field && (
        <AcousticOverlay
          field={field}
          leds={map3d?.leds}
          draw={fieldDraw}
          requestRender={requestRenderRef}
        />
      )}

      <svg
        ref={polySvgRef}
        style={{
          position: 'absolute',
          inset: 0,
          width: '100%',
          height: '100%',
          pointerEvents: 'none',
          overflow: 'visible',
        }}
      />

      <div
        ref={brushRingRef}
        style={{
          display: 'none',
          position: 'absolute',
          pointerEvents: 'none',
          borderRadius: '50%',
          border: '2px solid #38bdf8',
          boxShadow: '0 0 10px rgba(56, 189, 248, 0.45)',
        }}
      />

      {polyActive && (
        <div className="poly-draw-hud">
          <span>
            {captureTool?.mode === 'poly_erase'
              ? `Erase Polygon (${polyCount} pts): click around LEDs to remove`
              : `Polygon Lasso (${polyCount} pts): click corners around area to capture`}
          </span>
          {polyCount >= 3 && (
            <button type="button" className="mini-btn primary" onClick={() => finishPolyRef.current()}>
              Close &amp; Capture
            </button>
          )}
          {polyCount > 0 && (
            <button type="button" className="mini-btn" onClick={() => undoPolyRef.current()}>
              Undo
            </button>
          )}
          <button type="button" className="mini-btn" onClick={() => cancelPolyRef.current()}>
            Cancel
          </button>
        </div>
      )}
    </div>
  )
})
