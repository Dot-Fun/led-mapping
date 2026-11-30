import React, { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { Map3DResult, MappedLED3D, SolvedCameraPose } from '../types'

export interface PlaneEditorState {
  visible: boolean
  normal: [number, number, number]
  d_start: number
  d_end: number
  focusCenter?: [number, number, number]
  focusSpan?: number
}

export interface PaintToolState {
  active: boolean
  mode: 'add' | 'erase'
  radiusPx: number
  groupLedIds: Set<number>
  color: string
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
  paintTool?: PaintToolState | null
  onPaintLeds?: (mode: 'add' | 'erase', ids: number[]) => void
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
  paintTool,
  onPaintLeds,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const brushRingRef = useRef<HTMLDivElement | null>(null)
  const pointsRef = useRef<THREE.Points | null>(null)
  const camGroupRef = useRef<THREE.Group | null>(null)
  const planeGroupRef = useRef<THREE.Group | null>(null)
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
  const paintToolRef = useRef<PaintToolState | null | undefined>(paintTool)
  paintToolRef.current = paintTool
  const onPaintLedsRef = useRef(onPaintLeds)
  onPaintLedsRef.current = onPaintLeds
  const requestRenderRef = useRef<() => void>(() => {})

  useEffect(() => {
    selectedIdRef.current = selectedLedId
    requestRenderRef.current()
  }, [selectedLedId])

  useEffect(() => {
    const el = mountRef.current
    if (!el) return

    const scene = new THREE.Scene()
    // Warm dotfun obsidian canvas (tinted toward #100f0f, never sterile blue-black)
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

      // Subtle inner crosshair so tilt & position are easy to read in 3D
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
    let dragHitPoint = new THREE.Vector3()
    let dragNormal = new THREE.Vector3(0, -1, 0)
    const dragVirtualPlane = new THREE.Plane()
    const dragCurPt = new THREE.Vector3()
    let suppressNextClick = false
    let paintingStroke = false
    const projVec = new THREE.Vector3()

    const applyBrushAt = (clientX: number, clientY: number) => {
      const pt = paintToolRef.current
      const cb = onPaintLedsRef.current
      const cam = cameraRef.current
      if (!pt?.active || !cb || !cam) return
      const rect = renderer.domElement.getBoundingClientRect()
      const cx = clientX - rect.left
      const cy = clientY - rect.top
      const r2 = pt.radiusPx * pt.radiusPx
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
        cb(pt.mode, hitIds)
      }
    }

    const updateBrushRing = (ev: PointerEvent | null) => {
      const ring = brushRingRef.current
      const pt = paintToolRef.current
      if (!ring) return
      if (!ev || !pt?.active) {
        ring.style.display = 'none'
        return
      }
      const rect = renderer.domElement.getBoundingClientRect()
      const d = pt.radiusPx * 2
      ring.style.display = 'block'
      ring.style.width = `${d}px`
      ring.style.height = `${d}px`
      ring.style.left = `${ev.clientX - rect.left - pt.radiusPx}px`
      ring.style.top = `${ev.clientY - rect.top - pt.radiusPx}px`
      ring.style.borderColor = pt.mode === 'erase' ? '#f87171' : pt.color
      ring.style.background = pt.mode === 'erase' ? 'rgba(248,113,113,0.12)' : 'rgba(56,189,248,0.10)'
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
      const pt = paintToolRef.current
      if (pt?.active && ev.button === 0) {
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

    const handlePointerMove = (ev: PointerEvent) => {
      setPointerFromEvent(ev)
      if (paintToolRef.current?.active) {
        updateBrushRing(ev)
        renderer.domElement.style.cursor = 'crosshair'
        if (paintingStroke) {
          applyBrushAt(ev.clientX, ev.clientY)
        }
        return
      }
      updateBrushRing(null)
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
      if (planeGroup.visible) {
        const hover = hitTestPlanes()
        renderer.domElement.style.cursor = hover ? 'ns-resize' : ''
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

      // Check camera frustums first when cameras are visible so clicking a cone selects that camera shot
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

      if (!pointsRef.current) return
      const hits = raycaster.intersectObject(pointsRef.current)
      if (hits.length > 0 && hits[0].index !== undefined) {
        const led = visibleLedsRef.current[hits[0].index]
        if (led) onSelectLed(led)
      }
    }
    renderer.domElement.addEventListener('pointerdown', handlePointerDown)
    renderer.domElement.addEventListener('pointermove', handlePointerMove)
    renderer.domElement.addEventListener('pointerup', handlePointerUp)
    renderer.domElement.addEventListener('pointercancel', handlePointerUp)
    renderer.domElement.addEventListener('pointerleave', handlePointerLeave)
    renderer.domElement.addEventListener('click', handleClick)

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
      spriteTex.dispose()
      haloGeo.dispose()
      haloMat.dispose()
      controls.dispose()
      renderer.dispose()
      el.removeChild(renderer.domElement)
    }
  }, [onSelectLed, onSelectCamera])

  // Rebuild geometry when map3d changes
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

    // Draw solved camera frustums in dotfun vermilion + gold (clickable to inspect/delete!)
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

  // Fast in-place WebGL color-buffer updater (zero React re-renders during live playback!)
  const applyLiveRgbDirect = useRef<(rgb: Uint8Array) => void>(() => {})
  applyLiveRgbDirect.current = (rgb: Uint8Array) => {
    const pts = pointsRef.current
    if (!pts || colorMode !== 'live') return
    if (paintToolRef.current?.active) return  // keep painted-group overlay crisp while brushing!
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

  // Subscribe directly to binary WebSocket RGB stream without re-rendering React
  useEffect(() => {
    if (colorMode !== 'live') return
    return subscribeLiveRgb((rgb) => {
      applyLiveRgbDirect.current(rgb)
    })
  }, [colorMode, subscribeLiveRgb])

  // Update LED colors on mode / map / selection change + position selection halo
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

    const paintActive = Boolean(paintTool?.active)
    const paintColor = new THREE.Color(paintTool?.color || '#38bdf8')

    for (let i = 0; i < mapped.length; i++) {
      const led = mapped[i]
      if (paintActive && paintTool) {
        if (paintTool.groupLedIds.has(led.global_id)) {
          colAttr.setXYZ(i, paintColor.r, paintColor.g, paintColor.b)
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
        colAttr.setXYZ(i, 1.0, 0.14, 0.14) // bright RED = offline WLED controller
        continue
      }
      if (colorMode === 'live' && liveRgb && led.global_id * 3 + 2 < liveRgb.length) {
        const r = liveRgb[led.global_id * 3] / 255
        const g = liveRgb[led.global_id * 3 + 1] / 255
        const b = liveRgb[led.global_id * 3 + 2] / 255
        // Keep unlit LEDs subtly visible as warm embers in the dark stage
        colAttr.setXYZ(i, Math.max(r, 0.14), Math.max(g, 0.11), Math.max(b, 0.09))
      } else if (colorMode === 'coverage') {
        if (led.source === 'measured') {
          colAttr.setXYZ(i, 0.18, 0.9, 0.48) // emerald green = measured
        } else {
          colAttr.setXYZ(i, 0.18, 0.56, 1.0) // vivid blue = interpolated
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
  }, [liveRgbRef, map3d, colorMode, selectedLedId, offlineControllerIds, paintTool])

  // Keep 3D Parallel Planes synchronized with editor state
  useEffect(() => {
    planeGroupRef.current?.userData.sync?.(planeEditor)
    requestRenderRef.current()
  }, [planeEditor])

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', minHeight: 480 }}>
      <div ref={mountRef} style={{ width: '100%', height: '100%', minHeight: 480 }} />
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
    </div>
  )
})
