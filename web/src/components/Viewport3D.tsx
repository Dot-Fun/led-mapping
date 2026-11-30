import React, { useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { GroupShape, LEDGroup, Map3DResult, MappedLED3D, SolvedCameraPose } from '../types'
import { convexHullXZ, pointInPolygon2D, shapeCenter, translateShape } from '../utils/groupGeometry'

export interface PlaneEditorState {
  visible: boolean
  normal: [number, number, number]
  d_start: number
  d_end: number
  focusCenter?: [number, number, number]
  focusSpan?: number
}

export type CaptureToolMode =
  | 'orbit'
  | 'paint_add'
  | 'paint_erase'
  | 'poly_add'
  | 'poly_erase'
  | 'draw_prism'

export interface CaptureToolState {
  mode: CaptureToolMode
  radiusPx: number
  groupLedIds: Set<number>
  color: string
  prismYMin: number
  prismYMax: number
}

interface Props {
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
  groups?: LEDGroup[]
  showGroups3d?: boolean
  selectedGroupId?: string | null
  editingGroupId?: string | null
  onSelectGroup?: (groupId: string) => void
  captureTool?: CaptureToolState | null
  onPaintLeds?: (mode: 'add' | 'erase', ids: number[]) => void
  onFinishPrism?: (polygonXZ: [number, number][], yMin: number, yMax: number) => void
  onMoveGroupShape?: (groupId: string, nextShape: GroupShape) => void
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

function buildExtrudedPrismGeometry(polyXZ: [number, number][], yMin: number, yMax: number): THREE.ExtrudeGeometry {
  const sh = new THREE.Shape()
  sh.moveTo(polyXZ[0][0], -polyXZ[0][1])
  for (let i = 1; i < polyXZ.length; i++) {
    sh.lineTo(polyXZ[i][0], -polyXZ[i][1])
  }
  sh.closePath()
  const height = Math.max(0.04, yMax - yMin)
  const geom = new THREE.ExtrudeGeometry(sh, { depth: height, bevelEnabled: false })
  // rotateX(-PI/2) maps (x, -z, h) -> (x, +h, +z), matching world coordinates 1:1
  geom.rotateX(-Math.PI / 2)
  geom.translate(0, yMin, 0)
  return geom
}

function disposeObject3D(obj: THREE.Object3D) {
  obj.traverse((child) => {
    const mesh = child as THREE.Mesh
    if (mesh.geometry) mesh.geometry.dispose()
    if (mesh.material) {
      if (Array.isArray(mesh.material)) mesh.material.forEach((m) => m.dispose())
      else mesh.material.dispose()
    }
  })
}

export const Viewport3D: React.FC<Props> = React.memo(({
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
  groups = [],
  showGroups3d = true,
  selectedGroupId = null,
  editingGroupId = null,
  onSelectGroup,
  captureTool,
  onPaintLeds,
  onFinishPrism,
  onMoveGroupShape,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const brushRingRef = useRef<HTMLDivElement | null>(null)
  const polySvgRef = useRef<SVGSVGElement | null>(null)
  const labelRefs = useRef<Map<string, HTMLButtonElement>>(new Map())
  const groupAnchorsRef = useRef<Map<string, THREE.Vector3>>(new Map())

  const pointsRef = useRef<THREE.Points | null>(null)
  const camGroupRef = useRef<THREE.Group | null>(null)
  const planeGroupRef = useRef<THREE.Group | null>(null)
  const groupVolsRef = useRef<THREE.Group | null>(null)
  const selectHaloRef = useRef<THREE.Mesh | null>(null)
  const visibleLedsRef = useRef<MappedLED3D[]>([])
  const sceneBoundsRef = useRef<{ center: THREE.Vector3; span: number }>({
    center: new THREE.Vector3(0, 0, 0),
    span: 2.0,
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
  const groupsRef = useRef<LEDGroup[]>(groups)
  groupsRef.current = groups
  const showGroups3dRef = useRef<boolean>(showGroups3d)
  showGroups3dRef.current = showGroups3d
  const editingGroupIdRef = useRef<string | null>(editingGroupId)
  editingGroupIdRef.current = editingGroupId
  const onSelectGroupRef = useRef(onSelectGroup)
  onSelectGroupRef.current = onSelectGroup
  const captureToolRef = useRef<CaptureToolState | null | undefined>(captureTool)
  captureToolRef.current = captureTool
  const onPaintLedsRef = useRef(onPaintLeds)
  onPaintLedsRef.current = onPaintLeds
  const onFinishPrismRef = useRef(onFinishPrism)
  onFinishPrismRef.current = onFinishPrism
  const onMoveGroupShapeRef = useRef(onMoveGroupShape)
  onMoveGroupShapeRef.current = onMoveGroupShape
  const requestRenderRef = useRef<() => void>(() => {})

  // Polygon / 3D Prism drawing state (refs for 60fps SVG redraw + tiny counter for toolbar)
  const polyScreenPtsRef = useRef<[number, number][]>([])
  const prismWorldPtsRef = useRef<[number, number][]>([])
  const polyCursorRef = useRef<[number, number] | null>(null)
  const [polyCount, setPolyCount] = useState(0)

  const syncPolySvgRef = useRef<() => void>(() => {})
  const finishPolyRef = useRef<() => void>(() => {})
  const cancelPolyRef = useRef<() => void>(() => {})
  const undoPolyRef = useRef<() => void>(() => {})

  // Reset in-progress polygon whenever capture tool mode changes
  useEffect(() => {
    polyScreenPtsRef.current = []
    prismWorldPtsRef.current = []
    polyCursorRef.current = null
    setPolyCount(0)
    syncPolySvgRef.current()
  }, [captureTool?.mode, editingGroupId])

  useEffect(() => {
    selectedIdRef.current = selectedLedId
    requestRenderRef.current()
  }, [selectedLedId])

  // Keyboard shortcuts while drawing polygon / 3D prism
  useEffect(() => {
    const mode = captureTool?.mode
    if (mode !== 'poly_add' && mode !== 'poly_erase' && mode !== 'draw_prism') return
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

    const spriteTex = createLedSpriteTexture()
    spriteTexRef.current = spriteTex

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08

    const grid = new THREE.GridHelper(6, 24, 0x2f2621, 0x1a1513)
    grid.position.y = -1.2
    scene.add(grid)

    const axes = new THREE.AxesHelper(0.55)
    scene.add(axes)

    const camGroup = new THREE.Group()
    scene.add(camGroup)
    camGroupRef.current = camGroup

    // 3D Group Volumes (translucent wireframes & clickable group zones)
    const groupVols = new THREE.Group()
    scene.add(groupVols)
    groupVolsRef.current = groupVols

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

    // Pulsing vermilion selection halo around the active LED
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

    const projectWorldToScreen = (wx: number, wy: number, wz: number): [number, number, number] => {
      const rect = renderer.domElement.getBoundingClientRect()
      projVec.set(wx, wy, wz).project(camera)
      return [
        (projVec.x * 0.5 + 0.5) * rect.width,
        (-projVec.y * 0.5 + 0.5) * rect.height,
        projVec.z,
      ]
    }

    const updateGroupLabels = () => {
      const visible = showGroups3dRef.current
      const rect = renderer.domElement.getBoundingClientRect()
      const anchors = groupAnchorsRef.current
      labelRefs.current.forEach((btn, gid) => {
        if (!visible) {
          btn.style.display = 'none'
          return
        }
        const pt = anchors.get(gid)
        if (!pt) {
          btn.style.display = 'none'
          return
        }
        projVec.copy(pt).project(camera)
        if (projVec.z < -1 || projVec.z > 1) {
          btn.style.display = 'none'
          return
        }
        const sx = (projVec.x * 0.5 + 0.5) * rect.width
        const sy = (-projVec.y * 0.5 + 0.5) * rect.height
        if (sx < -80 || sx > rect.width + 80 || sy < -40 || sy > rect.height + 40) {
          btn.style.display = 'none'
          return
        }
        btn.style.display = 'inline-flex'
        btn.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px) translate(-50%, -100%)`
      })
    }

    const syncPolySvg = () => {
      const svg = polySvgRef.current
      if (!svg) return
      const ct = captureToolRef.current
      const mode = ct?.mode
      const isPoly = mode === 'poly_add' || mode === 'poly_erase' || mode === 'draw_prism'
      if (!isPoly) {
        svg.innerHTML = ''
        return
      }
      const color = mode === 'poly_erase' ? '#f87171' : ct?.color || '#38bdf8'
      let screenPts: [number, number][] = []
      if (mode === 'draw_prism') {
        const yMid = 0.5 * ((ct?.prismYMin ?? -0.5) + (ct?.prismYMax ?? 0.5))
        screenPts = prismWorldPtsRef.current.map(([wx, wz]) => {
          const [sx, sy] = projectWorldToScreen(wx, yMid, wz)
          return [sx, sy] as [number, number]
        })
      } else {
        screenPts = polyScreenPtsRef.current
      }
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
          const closeDist = Math.hypot(cur[0] - first[0], cur[1] - first[1])
          if (closeDist <= 16) {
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

    const scheduleFrame = () => {
      if (raf === 0) {
        raf = requestAnimationFrame(renderTick)
      }
    }

    const renderTick = () => {
      raf = 0
      controls.update()
      const haloActive = Boolean(selectHaloRef.current && selectHaloRef.current.visible)
      if (haloActive && selectHaloRef.current && cameraRef.current) {
        const t = clock.getElapsedTime()
        const pulse = 1.0 + 0.28 * Math.sin(t * 6.5)
        selectHaloRef.current.scale.setScalar(pulse)
        selectHaloRef.current.quaternion.copy(cameraRef.current.quaternion)
      }
      renderer.render(scene, camera)
      updateGroupLabels()
      if (captureToolRef.current?.mode === 'draw_prism' && prismWorldPtsRef.current.length > 0) {
        syncPolySvg()
      }
      if (dragging || dampFrames > 0 || haloActive) {
        if (!dragging && dampFrames > 0) dampFrames -= 1
        scheduleFrame()
      }
    }

    requestRenderRef.current = scheduleFrame

    const onControlStart = () => {
      dragging = true
      dampFrames = 30
      scheduleFrame()
    }
    const onControlChange = () => {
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

    const onSelectCameraRef = { current: onSelectCamera }
    let downX = 0
    let downY = 0
    let dragPlaneRole: 'start' | 'end' | null = null
    let dragPlaneStartD = 0
    const dragHitPoint = new THREE.Vector3()
    const dragNormal = new THREE.Vector3(0, -1, 0)
    const dragVirtualPlane = new THREE.Plane()
    const dragCurPt = new THREE.Vector3()
    let dragShapeGroupId: string | null = null
    let dragShapeInitial: GroupShape | null = null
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
      if (!ct) return
      if (ct.mode === 'draw_prism') {
        const pts = prismWorldPtsRef.current
        if (pts.length >= 3) {
          onFinishPrismRef.current?.(pts.slice(), ct.prismYMin, ct.prismYMax)
        }
        prismWorldPtsRef.current = []
        polyCursorRef.current = null
        setPolyCount(0)
        syncPolySvg()
        return
      }
      if (ct.mode === 'poly_add' || ct.mode === 'poly_erase') {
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
    }
    finishPolyRef.current = finishPolygon

    const cancelPolygon = () => {
      polyScreenPtsRef.current = []
      prismWorldPtsRef.current = []
      polyCursorRef.current = null
      setPolyCount(0)
      syncPolySvg()
    }
    cancelPolyRef.current = cancelPolygon

    const undoPolygon = () => {
      const mode = captureToolRef.current?.mode
      if (mode === 'draw_prism') {
        prismWorldPtsRef.current = prismWorldPtsRef.current.slice(0, -1)
        setPolyCount(prismWorldPtsRef.current.length)
      } else {
        polyScreenPtsRef.current = polyScreenPtsRef.current.slice(0, -1)
        setPolyCount(polyScreenPtsRef.current.length)
      }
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

    const hitTestShapeHandle = (): { groupId: string; point: THREE.Vector3 } | null => {
      if (!groupVolsRef.current || !editingGroupIdRef.current || !cameraRef.current) return null
      raycaster.setFromCamera(pointer, cameraRef.current)
      const hits = raycaster.intersectObjects(groupVolsRef.current.children, true)
      for (const h of hits) {
        const gid = h.object.userData?.dragShapeGroupId as string | undefined
        if (gid && gid === editingGroupIdRef.current) {
          return { groupId: gid, point: h.point.clone() }
        }
      }
      return null
    }

    const handlePointerDown = (ev: PointerEvent) => {
      downX = ev.clientX
      downY = ev.clientY
      setPointerFromEvent(ev)
      const ct = captureToolRef.current

      // 1. Brush paint/erase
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

      // 2. Polygon Lasso / 3D Prism vertex placement (left-click adds point; right-drag still orbits!)
      if ((ct?.mode === 'poly_add' || ct?.mode === 'poly_erase' || ct?.mode === 'draw_prism') && ev.button === 0) {
        const rect = renderer.domElement.getBoundingClientRect()
        const sx = ev.clientX - rect.left
        const sy = ev.clientY - rect.top
        suppressNextClick = true
        controls.enabled = false
        setTimeout(() => {
          controls.enabled = true
        }, 0)

        if (ct.mode === 'draw_prism') {
          const yMid = 0.5 * (ct.prismYMin + ct.prismYMax)
          const existing = prismWorldPtsRef.current
          if (existing.length >= 3) {
            const [fSx, fSy] = projectWorldToScreen(existing[0][0], yMid, existing[0][1])
            if (Math.hypot(sx - fSx, sy - fSy) <= 16) {
              finishPolygon()
              ev.stopPropagation()
              return
            }
          }
          raycaster.setFromCamera(pointer, camera)
          const horizPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -yMid)
          const hit = new THREE.Vector3()
          if (raycaster.ray.intersectPlane(horizPlane, hit)) {
            const rx = Math.round(hit.x * 1000) / 1000
            const rz = Math.round(hit.z * 1000) / 1000
            prismWorldPtsRef.current = [...existing, [rx, rz]]
            setPolyCount(prismWorldPtsRef.current.length)
            syncPolySvg()
          }
        } else {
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
        }
        ev.stopPropagation()
        return
      }

      // 3. Draggable 3D Shape center handle (when editing a group that has a 3D Box / Sphere / Prism)
      if (ev.button === 0 && editingGroupIdRef.current) {
        const shHit = hitTestShapeHandle()
        if (shHit && cameraRef.current) {
          const grp = groupsRef.current.find((g) => g.id === shHit.groupId)
          if (grp?.shape) {
            dragShapeGroupId = grp.id
            dragShapeInitial = JSON.parse(JSON.stringify(grp.shape)) as GroupShape
            dragHitPoint.copy(shHit.point)
            const camDir = new THREE.Vector3()
            cameraRef.current.getWorldDirection(camDir)
            dragVirtualPlane.setFromNormalAndCoplanarPoint(camDir.negate(), dragHitPoint)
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

      // 4. Draggable Cyan/Coral Parallel Planes (only when editing)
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
      if (mode === 'poly_add' || mode === 'poly_erase' || mode === 'draw_prism') {
        ev.preventDefault()
        ev.stopPropagation()
        // Double-click already fired pointerdown twice, so remove the duplicate last point if identical
        if (mode === 'draw_prism' && prismWorldPtsRef.current.length > 3) {
          const arr = prismWorldPtsRef.current
          const a = arr[arr.length - 1]
          const b = arr[arr.length - 2]
          if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.02) arr.pop()
        } else if (polyScreenPtsRef.current.length > 3) {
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

      if (ct?.mode === 'poly_add' || ct?.mode === 'poly_erase' || ct?.mode === 'draw_prism') {
        const rect = renderer.domElement.getBoundingClientRect()
        polyCursorRef.current = [ev.clientX - rect.left, ev.clientY - rect.top]
        renderer.domElement.style.cursor = 'crosshair'
        syncPolySvg()
        return
      }

      if (dragShapeGroupId && dragShapeInitial && cameraRef.current) {
        raycaster.setFromCamera(pointer, cameraRef.current)
        if (raycaster.ray.intersectPlane(dragVirtualPlane, dragCurPt)) {
          const delta = dragCurPt.clone().sub(dragHitPoint)
          const moved = translateShape(dragShapeInitial, delta.x, delta.y, delta.z)
          onMoveGroupShapeRef.current?.(dragShapeGroupId, moved)
          scheduleFrame()
        }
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

      if (editingGroupIdRef.current && hitTestShapeHandle()) {
        renderer.domElement.style.cursor = 'grab'
      } else if (planeGroup.visible && hitTestPlanes()) {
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
      if (dragShapeGroupId) {
        dragShapeGroupId = null
        dragShapeInitial = null
        controls.enabled = true
        renderer.domElement.style.cursor = ''
        try {
          renderer.domElement.releasePointerCapture(ev.pointerId)
        } catch {
          // ignore
        }
        scheduleFrame()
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

      // 1. Camera frustums
      if (camGroupRef.current && camGroupRef.current.children.length > 0 && onSelectCameraRef.current) {
        const camHits = raycaster.intersectObjects(camGroupRef.current.children, true)
        for (const h of camHits) {
          let cur: THREE.Object3D | null = h.object
          while (cur) {
            if (cur.userData?.solvedCamera) {
              onSelectCameraRef.current(cur.userData.solvedCamera as SolvedCameraPose)
              return
            }
            cur = cur.parent
          }
        }
      }

      // 2. Individual LED point
      if (pointsRef.current) {
        const hits = raycaster.intersectObject(pointsRef.current)
        if (hits.length > 0 && hits[0].index !== undefined) {
          const led = visibleLedsRef.current[hits[0].index]
          if (led) {
            onSelectLed(led)
            return
          }
        }
      }

      // 3. Clickable 3D Group volumes
      if (showGroups3dRef.current && groupVolsRef.current && onSelectGroupRef.current) {
        const volHits = raycaster.intersectObjects(groupVolsRef.current.children, true)
        for (const h of volHits) {
          let cur: THREE.Object3D | null = h.object
          while (cur) {
            if (typeof cur.userData?.ledGroupId === 'string') {
              onSelectGroupRef.current(cur.userData.ledGroupId)
              return
            }
            cur = cur.parent
          }
        }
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
      const w = el.clientWidth
      const h = Math.max(1, el.clientHeight)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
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
      renderer.dispose()
      el.removeChild(renderer.domElement)
    }
  }, [onSelectLed, onSelectCamera])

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
      disposeObject3D(ch)
      camGroup.remove(ch)
    }

    if (!map3d) {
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
      size: 0.045,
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
  }, [map3d, showCameras, selectedCameraViewId])

  // Rebuild 3D Group Volumes & Label Anchors whenever groups / selection / editing / visibility change
  useEffect(() => {
    const volRoot = groupVolsRef.current
    if (!volRoot) return
    while (volRoot.children.length > 0) {
      const ch = volRoot.children.pop()!
      disposeObject3D(ch)
      volRoot.remove(ch)
    }
    const anchors = new Map<string, THREE.Vector3>()
    groupAnchorsRef.current = anchors

    if (!showGroups3d || groups.length === 0) {
      requestRenderRef.current()
      return
    }

    const ledById = new Map<number, MappedLED3D>()
    if (map3d) {
      for (const l of map3d.leds) {
        if (l.source !== 'unmapped') ledById.set(l.global_id, l)
      }
    }

    for (const grp of groups) {
      const isEdit = grp.id === editingGroupId
      const isSel = grp.id === selectedGroupId || isEdit
      const col = new THREE.Color(grp.color || '#38bdf8')
      const fillOpacity = isEdit ? 0.16 : isSel ? 0.11 : grp.enabled ? 0.055 : 0.02
      const edgeOpacity = isEdit ? 0.96 : isSel ? 0.78 : grp.enabled ? 0.45 : 0.18

      const holder = new THREE.Group()
      holder.userData.ledGroupId = grp.id
      let meshGeom: THREE.BufferGeometry | null = null
      let anchorPos: THREE.Vector3 | null = null
      let handlePos: THREE.Vector3 | null = null

      const sh = grp.shape
      if (sh && sh.kind === 'box') {
        meshGeom = new THREE.BoxGeometry(
          Math.max(0.05, sh.size[0]),
          Math.max(0.05, sh.size[1]),
          Math.max(0.05, sh.size[2])
        )
        holder.position.set(sh.center[0], sh.center[1], sh.center[2])
        holder.rotation.y = (sh.yaw_deg * Math.PI) / 180
        anchorPos = new THREE.Vector3(sh.center[0], sh.center[1] + sh.size[1] * 0.5 + 0.05, sh.center[2])
        handlePos = new THREE.Vector3(0, 0, 0)
      } else if (sh && sh.kind === 'sphere') {
        const r = Math.max(0.05, sh.radius)
        meshGeom = new THREE.SphereGeometry(r, 24, 16)
        holder.position.set(sh.center[0], sh.center[1], sh.center[2])
        anchorPos = new THREE.Vector3(sh.center[0], sh.center[1] + r + 0.05, sh.center[2])
        handlePos = new THREE.Vector3(0, 0, 0)
      } else if (sh && sh.kind === 'prism' && sh.polygon_xz.length >= 3) {
        meshGeom = buildExtrudedPrismGeometry(sh.polygon_xz, sh.y_min, sh.y_max)
        const c = shapeCenter(sh)
        anchorPos = new THREE.Vector3(c[0], Math.max(sh.y_min, sh.y_max) + 0.05, c[2])
        handlePos = new THREE.Vector3(c[0], c[1], c[2])
      } else if (grp.led_ids.length > 0) {
        // Auto-compute tight extruded 2D XZ convex hull around this group's mapped LEDs
        const ptsXZ: [number, number][] = []
        let minY = Infinity, maxY = -Infinity
        let sumX = 0, sumZ = 0
        for (const gid of grp.led_ids) {
          const led = ledById.get(gid)
          if (!led) continue
          ptsXZ.push([led.x, led.z])
          if (led.y < minY) minY = led.y
          if (led.y > maxY) maxY = led.y
          sumX += led.x
          sumZ += led.z
        }
        if (ptsXZ.length >= 3) {
          const hull = convexHullXZ(ptsXZ, 0.03)
          if (hull.length >= 3) {
            const yLo = minY - 0.025
            const yHi = Math.max(yLo + 0.06, maxY + 0.025)
            meshGeom = buildExtrudedPrismGeometry(hull, yLo, yHi)
            let hx = 0, hz = 0
            for (const [x, z] of hull) {
              hx += x
              hz += z
            }
            anchorPos = new THREE.Vector3(hx / hull.length, yHi + 0.05, hz / hull.length)
          }
        }
        if (!meshGeom && ptsXZ.length > 0) {
          const cx = sumX / ptsXZ.length
          const cz = sumZ / ptsXZ.length
          const cy = 0.5 * (minY + maxY)
          meshGeom = new THREE.BoxGeometry(0.18, Math.max(0.12, maxY - minY + 0.06), 0.18)
          holder.position.set(cx, cy, cz)
          anchorPos = new THREE.Vector3(cx, maxY + 0.08, cz)
        }
      }

      if (!meshGeom) continue

      const fillMat = new THREE.MeshBasicMaterial({
        color: col,
        transparent: true,
        opacity: fillOpacity,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
      const mesh = new THREE.Mesh(meshGeom, fillMat)
      mesh.userData.ledGroupId = grp.id
      holder.add(mesh)

      const edgeGeom = new THREE.EdgesGeometry(meshGeom, sh?.kind === 'sphere' ? 22 : 12)
      const edgeMat = new THREE.LineBasicMaterial({
        color: col,
        transparent: true,
        opacity: edgeOpacity,
      })
      const edges = new THREE.LineSegments(edgeGeom, edgeMat)
      edges.userData.ledGroupId = grp.id
      holder.add(edges)

      // Draggable center orb when editing a group with an explicit 3D shape
      if (isEdit && sh && handlePos) {
        const orb = new THREE.Mesh(
          new THREE.SphereGeometry(0.055, 16, 16),
          new THREE.MeshBasicMaterial({ color: col })
        )
        orb.position.copy(handlePos)
        orb.userData.dragShapeGroupId = grp.id
        orb.userData.ledGroupId = grp.id
        holder.add(orb)
      }

      volRoot.add(holder)
      if (anchorPos) anchors.set(grp.id, anchorPos)
    }

    requestRenderRef.current()
  }, [groups, map3d, showGroups3d, selectedGroupId, editingGroupId])

  // Fast in-place WebGL color-buffer updater (zero React re-renders during live playback!)
  const applyLiveRgbDirect = useRef<(rgb: Uint8Array) => void>(() => {})
  applyLiveRgbDirect.current = (rgb: Uint8Array) => {
    const pts = pointsRef.current
    if (!pts || colorMode !== 'live') return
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
        arr[dst] = r > 0.14 ? r : 0.14
        arr[dst + 1] = g > 0.11 ? g : 0.11
        arr[dst + 2] = b > 0.09 ? b : 0.09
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

  // Update LED colors on mode / map / selection / capture tool change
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

    for (let i = 0; i < mapped.length; i++) {
      const led = mapped[i]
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
      if (colorMode === 'live' && liveRgb && led.global_id * 3 + 2 < liveRgb.length) {
        const r = liveRgb[led.global_id * 3] / 255
        const g = liveRgb[led.global_id * 3 + 1] / 255
        const b = liveRgb[led.global_id * 3 + 2] / 255
        colAttr.setXYZ(i, Math.max(r, 0.14), Math.max(g, 0.11), Math.max(b, 0.09))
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
  }, [liveRgbRef, map3d, colorMode, selectedLedId, offlineControllerIds, captureTool])

  // Keep 3D Parallel Planes synchronized with editor state
  useEffect(() => {
    planeGroupRef.current?.userData.sync?.(planeEditor)
    requestRenderRef.current()
  }, [planeEditor])

  const bindLabelRef = useCallback((gid: string) => (el: HTMLButtonElement | null) => {
    if (el) labelRefs.current.set(gid, el)
    else labelRefs.current.delete(gid)
  }, [])

  const polyActive =
    captureTool?.mode === 'poly_add' ||
    captureTool?.mode === 'poly_erase' ||
    captureTool?.mode === 'draw_prism'

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', minHeight: 480, overflow: 'hidden' }}>
      <div ref={mountRef} style={{ width: '100%', height: '100%', minHeight: 480 }} />

      {/* Interactive SVG overlay for Polygon Lasso & 3D Extruded Prism drawing */}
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

      {/* Circular Paint/Erase Brush Cursor Ring */}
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

      {/* Floating 3D Group Name Badges (clickable to select group!) */}
      {showGroups3d && groups.length > 0 && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            pointerEvents: 'none',
            overflow: 'hidden',
          }}
        >
          {groups.map((grp) => {
            const isEdit = grp.id === editingGroupId
            const isSel = grp.id === selectedGroupId || isEdit
            return (
              <button
                key={grp.id}
                ref={bindLabelRef(grp.id)}
                type="button"
                className={`group-3d-badge ${isSel ? 'selected' : ''} ${isEdit ? 'editing' : ''} ${!grp.enabled ? 'disabled' : ''}`}
                style={{
                  display: 'none',
                  borderColor: isSel ? grp.color : undefined,
                }}
                onClick={(ev) => {
                  ev.stopPropagation()
                  onSelectGroup?.(grp.id)
                }}
                title={`${grp.name} (${grp.led_ids.length} LEDs · ${grp.animation.replace(/_/g, ' ')}) — Click to select`}
              >
                <span className="group-dot" style={{ background: grp.color }} />
                <span className="group-3d-name">{grp.name}</span>
                <span className="group-3d-anim">{grp.animation.replace(/_/g, ' ')}</span>
              </button>
            )
          })}
        </div>
      )}

      {/* Floating helper bar while drawing a Polygon Lasso or 3D Prism */}
      {polyActive && (
        <div className="poly-draw-hud">
          <span>
            {captureTool?.mode === 'draw_prism'
              ? `Draw 3D Prism (${polyCount} pts): click floor outline · right-drag to orbit`
              : captureTool?.mode === 'poly_erase'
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
