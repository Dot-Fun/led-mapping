import React, { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { Map3DResult, MappedLED3D, SolvedCameraPose } from '../types'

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
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const pointsRef = useRef<THREE.Points | null>(null)
  const camGroupRef = useRef<THREE.Group | null>(null)
  const selectHaloRef = useRef<THREE.Mesh | null>(null)
  const visibleLedsRef = useRef<MappedLED3D[]>([])
  const sceneRef = useRef<THREE.Scene | null>(null)
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null)
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null)
  const spriteTexRef = useRef<THREE.CanvasTexture | null>(null)
  const selectedIdRef = useRef<number | null>(null)
  const offlineIdsRef = useRef<Set<string>>(offlineControllerIds)
  offlineIdsRef.current = offlineControllerIds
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
    const handlePointerDown = (ev: PointerEvent) => {
      downX = ev.clientX
      downY = ev.clientY
    }
    const handleClick = (ev: MouseEvent) => {
      if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 6) return
      if (!cameraRef.current) return
      const rect = renderer.domElement.getBoundingClientRect()
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1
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

    for (let i = 0; i < mapped.length; i++) {
      const led = mapped[i]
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
  }, [liveRgbRef, map3d, colorMode, selectedLedId, offlineControllerIds])

  return <div ref={mountRef} style={{ width: '100%', height: '100%', minHeight: 480 }} />
})
