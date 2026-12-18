import { useLayoutEffect, useMemo, useRef, useState, type MutableRefObject, type PointerEvent } from 'react'
import * as THREE from 'three'
import type { AcousticOverlayProps } from '../acoustic'
import type { useField } from './AcousticField'
import type { MappedLED3D } from '../types'
import './AcousticOverlay.css'

export type AcousticDraw = (renderer: THREE.WebGLRenderer) => void
export type ProjectedField = NonNullable<ReturnType<typeof useField>['projection']>
export type PlacePins = (camera: THREE.PerspectiveCamera, w: number, h: number) => void

export function FieldPins({field, leds, paint, place, requestRender}: {
  field: ProjectedField
  leds: MappedLED3D[]
  paint: boolean
  place: MutableRefObject<PlacePins | null>
  requestRender: MutableRefObject<() => void>
}) {
  const layer = useRef<HTMLDivElement>(null)
  const anchors = useMemo(() => {
    const byBox = new Map<string, MappedLED3D>()
    for (const l of leds) {
      if (l.source === 'measured' && l.led_index < (byBox.get(l.controller_id)?.led_index ?? 5)) {
        byBox.set(l.controller_id, l)
      }
    }
    return byBox
  }, [leds])
  const pins = field.mics.flatMap(m => {
    if (m.x == null || m.z == null) return []
    // Manual placement supplies only XZ. Automatic pins have an actual LED height.
    const y = m.position === 'manual' ? 0 : anchors.get(m.id)?.y ?? 0
    return [{m, point: new THREE.Vector3(m.x, y, m.z)}]
  })

  useLayoutEffect(() => {
    const elements = layer.current!.querySelectorAll<HTMLButtonElement>('button')
    const guides = layer.current!.querySelectorAll<SVGGElement>('g')
    const p = new THREE.Vector3()
    place.current = (camera, w, h) => {
      const width = w < 480 ? 86 : 124
      const min = Math.min(68, h / 2), max = Math.max(min, h - (paint ? 100 : 68))
      const visible = pins.flatMap(({point, m}, i) => {
        p.copy(point).project(camera)
        const hidden = Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)) > 1
        elements[i].hidden = hidden
        guides[i].style.display = hidden ? 'none' : ''
        return hidden ? [] : [{x: (1+p.x)*w/2, y: (1-p.y)*h/2, point, m, i}]
      })
      // Rank free label slots by distance, preferring ones that won't cover a microphone.
      const occupied: [number, number][] = []
      visible.forEach(({x, y, point, m, i}) => {
        const node = elements[i]
        const guide = guides[i]
        const left = width / 2 + 6, right = w - left
        let u = Math.max(left, Math.min(right, x)), v = Math.max(min, Math.min(max, y - 34))
        let score = Infinity
        for (let row = min; row <= max; row += 34) {
          if ((row-y)**2 > score) continue
          const taken = occupied.filter(([,b]) => Math.abs(b-row) < 34)
          const options = [Math.max(left, Math.min(right, x)), left, right,
            ...taken.flatMap(([a]) => [a-width-4, a+width+4])]
          for (const col of options) {
            if (col < left || col > right || taken.some(([a]) => Math.abs(a-col) < width+4)) continue
            const covers = visible.some(q => Math.abs(q.x-col) < width/2+6 && Math.abs(q.y-row) < 20)
            const cost = (x-col)**2 + (y-row)**2 + (covers ? 16000 : 0) + (row > y ? 400 : 0)
            if (cost < score) { score = cost; u = col; v = row }
          }
        }
        occupied.push([u,v])
        node.style.transform = `translate(${u-width/2}px, ${v-15}px)`
        node.style.width = width + 'px'
        guide.setAttribute('transform', `translate(${u},${v})`)
        const line = guide.querySelector('line')!
        line.setAttribute('x2', String(x-u))
        line.setAttribute('y2', String(y-v))
        const dot = guide.querySelector('circle')!
        dot.setAttribute('cx', String(x-u))
        dot.setAttribute('cy', String(y-v))
        const glow = guide.querySelector('ellipse')
        if (glow) {
          const r = Math.min(w, Math.max(8, h * camera.projectionMatrix.elements[5] * m.radius / (2 * camera.position.distanceTo(point))))
          glow.setAttribute('cx', String(x-u))
          glow.setAttribute('cy', String(y-v))
          glow.setAttribute('rx', String(r))
          glow.setAttribute('ry', String(r * Math.max(.16, Math.abs(camera.matrixWorld.elements[9]))))
        }
      })
    }
    requestRender.current()
    return () => { place.current = null }
  }, [pins, paint, place, requestRender])

  return <div className="field-pins" ref={layer} role="group" aria-label="Acoustic Field overlay">
    {!pins.length && <span>No microphone positions · Place a box in Field</span>}
    <svg width="100%" height="100%" aria-hidden="true">
      {pins.map(({m}) => <g key={m.id}>
        {!paint && field.enabled && m.online && !m.muted && m.activity > 0 &&
          <ellipse fill="currentColor" opacity={m.activity * .22} />}
        <line stroke="currentColor" opacity=".65" />
        <circle r="3" fill="currentColor"/>
      </g>)}
    </svg>
    {pins.map(({m}) => {
      const level = field.enabled && m.online && !m.muted ? m.activity : 0
      const status = m.muted ? 'Muted' : !field.enabled ? 'Off' : !m.online ? 'Offline' : Math.round(level * 100) + '%'
      const label = `${m.name} · ${status} · ${m.position} · Open in Field`
      const shortName = m.name.split(' ')[0]
      return <button type="button" key={m.id} aria-label={label} title={label}
        aria-pressed={field.selected === m.id} onClick={() => field.onSelect(m.id)}>
        <b>{shortName}<span>{m.name.slice(shortName.length)}</span></b>{status}
        <i style={{transform: `scaleX(${level})`}} />
      </button>
    })}
  </div>
}

interface Props {
  field: AcousticOverlayProps
  leds?: MappedLED3D[]
  draw: MutableRefObject<AcousticDraw | null>
  requestRender: MutableRefObject<() => void>
}

function projection(leds: MappedLED3D[], w: number, h: number, bounds: THREE.Box2) {
  for (const led of leds) bounds.expandByPoint(new THREE.Vector2(led.x, led.z))
  const center = bounds.getCenter(new THREE.Vector2())
  const size = bounds.getSize(new THREE.Vector2())
  const scale = Math.min(Math.max(1, w - 84) / (size.x || size.y || 2), Math.max(1, h - 88) / (size.y || size.x || 2))
  const x = (v: number) => w / 2 + (v - center.x) * scale
  const y = (v: number) => h / 2 + (v - center.y) * scale
  return { w, h, scale, x, y, point: (u: number, v: number) => [(u - x(0)) / scale, (v - y(0)) / scale] as const }
}

// Use the same bounded Gaussian union as the renderer. A quiet mic supplies context,
// while an offline mic contributes neither a background tint nor a signal.
const fieldShader = `
  uniform vec4 mic[64];
  uniform int count;
  uniform float zone[64];
  uniform float selectedZone;
  uniform vec3 selected;
  vec3 field(vec2 p, float component) {
    float quiet = 1., remaining = 1.;
    for (int i = 0; i < count; ++i) {
      if (component >= 0. && component != zone[i]) continue;
      vec2 d = (p - mic[i].xy) / mic[i].z;
      float weight = exp(-.5 * dot(d, d));
      remaining *= 1. - mic[i].w * weight;
      quiet *= 1. - weight;
    }
    vec2 d = (p - selected.xy) / max(.01, selected.z);
    return vec3(1. - remaining, 1. - quiet, selected.z > 0. && (component < 0. || selectedZone == component) ? exp(-.5 * dot(d,d)) : 0.);
  }
`

function makeLayer(leds: MappedLED3D[], view: ReturnType<typeof projection>) {
  const { w, h, scale, x, y } = view
  const camera = new THREE.OrthographicCamera(0, w, 0, -h, 0, 2)
  camera.position.z = 1
  const scene = new THREE.Scene()
  const uniforms = {
    mic: { value: new Float32Array(64 * 4) }, count: { value: 0 },
    zone: { value: new Float32Array(64) }, selectedZone: { value: 0 },
    selected: { value: new THREE.Vector3() }, pixelRatio: { value: 1 },
  }
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.ShaderMaterial({
    uniforms,
    depthWrite: false,
    vertexShader: `
      varying vec2 p;
      void main() {
        vec4 pos = modelViewMatrix * vec4(position, 1.);
        p = vec2(pos.x, -pos.y);
        gl_Position = projectionMatrix * pos;
      }`,
    fragmentShader: fieldShader + `
      varying vec2 p;
      void main() {
        vec3 f = field(p, -1.);
        vec3 base = vec3(.051, .043, .039) + f.y * vec3(.066,.047,.034) + f.z * vec3(.11,.082,.03);
        float dots = 1. - smoothstep(.45, 1.3, length(mod(p, 24.) - 12.));
        base += dots * (.06 + .14 * f.y);
        vec3 heat = mix(vec3(.62,.14,.015), vec3(1.,.65,.18), smoothstep(.3,1.,f.x));
        vec3 rgb = mix(base, heat, sqrt(f.x) * .74);
        float band = f.x * 7.;
        float edge = abs(fract(band + .5) - .5);
        float line = 1. - smoothstep(.0, max(.001,fwidth(band)), edge);
        rgb += vec3(.26,.21,.12) * line * smoothstep(.06,.13,f.x);
        gl_FragColor = vec4(rgb, 1.);
      }`,
  }))
  ground.position.set(w / 2, -h / 2, 0)
  const positions = new Float32Array(leds.length * 3)
  leds.forEach((led, i) => {
    positions[i * 3] = x(led.x)
    positions[i * 3 + 1] = -y(led.z)
    positions[i * 3 + 2] = led.component_id
  })
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  const bulbs = new THREE.Points(geometry, new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthTest: false,
    vertexShader: fieldShader + `
      varying vec3 tint;
      uniform float pixelRatio;
      void main() {
        vec3 f = field(vec2(position.x, -position.y), position.z);
        tint = mix(vec3(.29,.26,.24), vec3(.59,.52,.42), f.y);
        tint = mix(tint, vec3(1.,.8,.42), f.z);
        tint = mix(tint, vec3(1.,.69,.24), smoothstep(.0,.4,f.x));
        tint = mix(tint, vec3(1.,.99,.92), smoothstep(.36,.94,f.x));
        gl_PointSize = pixelRatio * (3.1 + f.x * 2.5 + f.z);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position.xy, 0., 1.);
      }`,
    fragmentShader: `
      varying vec3 tint;
      void main() {
        gl_FragColor = vec4(tint, 1. - smoothstep(.28, .5, length(gl_PointCoord - .5)));
      }`,
  }))
  // The Z attribute carries component IDs rather than depth in this projection.
  bulbs.frustumCulled = false
  scene.add(ground, bulbs)
  return {
    render(renderer: THREE.WebGLRenderer, field: AcousticOverlayProps) {
      let count = 0
      uniforms.selected.value.set(0, 0, 0)
      for (const m of field.mics) {
        if (m.x == null || m.z == null || m.radius <= 0) continue
        if (m.id === field.selected) {
          uniforms.selected.value.set(x(m.x), y(m.z), m.radius * scale)
          uniforms.selectedZone.value = m.component ?? 0
        }
        if (!m.online || m.muted || count >= 64) continue
        uniforms.zone.value[count] = m.component ?? 0
        uniforms.mic.value.set([x(m.x), y(m.z), m.radius * scale, m.activity], 4 * count++)
      }
      uniforms.count.value = count
      uniforms.pixelRatio.value = renderer.getPixelRatio()
      renderer.render(scene, camera)
    },
    dispose() {
      ground.geometry.dispose()
      ground.material.dispose()
      geometry.dispose()
      bulbs.material.dispose()
    },
  }
}

export function AcousticOverlay({ field, leds, draw, requestRender }: Props) {
  const container = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState([1, 1])
  const [cursor, setCursor] = useState<[number, number] | null>(null)
  const lastDrag = useRef(0)
  const mapped = useMemo(() => leds?.filter(l => l.source === 'measured' || l.source === 'interpolated') ?? [], [leds])
  const pinsBox = new THREE.Box2()
  for (const m of field.mics) {
    if (m.x != null && m.z != null) pinsBox.expandByPoint(new THREE.Vector2(m.x, m.z))
  }
  const view = useMemo(() => projection(mapped, size[0], size[1], pinsBox.clone()),
    [mapped, size, pinsBox.min.x, pinsBox.max.x, pinsBox.min.y, pinsBox.max.y])
  const data = useRef(field)
  data.current = field

  useLayoutEffect(() => {
    const el = container.current!
    const measure = () => setSize([Math.max(1, el.clientWidth), Math.max(1, el.clientHeight)])
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    measure()
    return () => observer.disconnect()
  }, [])
  useLayoutEffect(() => {
    const layer = makeLayer(mapped, view)
    draw.current = renderer => layer.render(renderer, data.current)
    requestRender.current()
    return () => {
      draw.current = null
      layer.dispose()
      requestRender.current()
    }
  }, [view, mapped, draw, requestRender])
  useLayoutEffect(() => { requestRender.current() }, [field, requestRender])
  useLayoutEffect(() => { setCursor(null) }, [field.mode, view])

  const { x, y, w, h } = view
  const action = field.mode !== 'inspect'
  function send(u: number, v: number) {
    let point = view.point(u, v)
    if (field.mode === 'place') {
      let closest = 9
      for (const led of mapped) {
        const dist = Math.hypot(x(led.x) - u, y(led.z) - v)
        if (dist < closest) {
          closest = dist
          point = [led.x, led.z]
        }
      }
    }
    field.onPoint(...point)
  }

  function handlePointer(e: PointerEvent<HTMLDivElement>) {
    if (!action || !e.isPrimary || (e.type === 'pointerdown' && e.button !== 0)) return
    const el = e.currentTarget
    if (e.type === 'pointerdown') el.setPointerCapture(e.pointerId)
    else if (!el.hasPointerCapture(e.pointerId)) return
    const rect = el.getBoundingClientRect()
    const u = e.clientX - rect.left, v = e.clientY - rect.top
    if (u < 0 || u > w || v < 0 || v > h) return
    setCursor([u, v])
    if (field.mode === 'simulate' ? e.type === 'pointerdown' || performance.now() - lastDrag.current >= 60 : e.type === 'pointerup') {
      send(u, v)
      lastDrag.current = performance.now()
    }
  }

  const pins = field.mics.flatMap(m => m.x == null || m.z == null ? [] : [{ m, u: x(m.x), v: y(m.z) }])
  const occupied = pins.map(({ u, v }) => ({ u, v, width: 32 }))
  return <div ref={container} className="acoustic-map" data-mode={field.mode}
    aria-label={action ? 'Move with arrow keys and press Enter to mark a point' : 'Microphone positions'}
    role="group" tabIndex={action ? 0 : undefined}
    onPointerDown={handlePointer} onPointerMove={handlePointer} onPointerUp={handlePointer}
    onFocus={e => { if (action && e.target === e.currentTarget) setCursor([w/2, h/2]) }}
    onKeyDown={e => {
      if (!action) return
      const [u,v] = cursor ?? [w / 2, h / 2]
      const step = e.shiftKey ? 1 : 10
      if (e.key === 'Enter') send(u,v)
      else if (e.key === 'ArrowRight') setCursor([Math.min(w,u+step),v])
      else if (e.key === 'ArrowLeft') setCursor([Math.max(0,u-step),v])
      else if (e.key === 'ArrowUp') setCursor([u,Math.max(0,v-step)])
      else if (e.key === 'ArrowDown') setCursor([u,Math.min(h,v+step)])
      else return
      e.preventDefault()
    }}>
    <span className="acoustic-axis">Top view · ↑ −Z &nbsp; → +X</span>
    <span className="acoustic-key">
      {field.mode === 'walk' ? '✓ Heard   ~ Weak   × Missed' : <>Quiet <i /> Active</>}
    </span>
    {pins.map(({m, u, v}) => {
      const selected = field.selected === m.id
      const status = m.muted ? 'Muted' : !m.online ? 'Offline' : Math.round(m.activity * 100) + '%'
      const name = w < 550 ? m.name.split(' ')[0] : m.name
      const width = Math.min(w < 550 ? 122 : 178, Math.ceil(name.length * 8) + (status.endsWith('%') ? 60 : 71))
      const side = u > w/2 ? 1 : -1
      const choices = [side, -side].flatMap(dir => [0,-28,28,-56,56].map(dy => ({
        u: u + dir * (width/2 + 20), v: v + dy, width,
      })))
      const label = choices.find(c => c.u >= width/2 && c.u <= w - width/2 && c.v > 36 && c.v < h-36 &&
        occupied.every(q => Math.abs(q.v-c.v)>24 || Math.abs(q.u-c.u)>(q.width+width)/2))
      if (label) occupied.push(label)
      const title = [m.name, status, m.position].join(' · ')
      return <button type="button" key={m.id} className="acoustic-pin" style={{left: u, top: v}}
        title={title} aria-label={title} aria-pressed={selected} disabled={action}
        data-status={m.muted || !m.online ? 'silent' : 'live'} data-position={m.position}
        onClick={() => field.onSelect(m.id)}>
        <i />
        {label && label.v !== v && <svg aria-hidden="true" width="44" height="44">
          <line x1="22" y1="22" x2={label.u > u ? 42 : 2} y2={22 + label.v - v} stroke="currentColor" />
        </svg>}
        {label && <span style={{ left: 22 + label.u-u-width/2, top: 10 + label.v-v, width }}>
          <b>{name}</b>{status}
        </span>}
      </button>
    })}
    {field.marks.map((mark,i) => <span key={i} className="acoustic-mark" data-result={mark.result}
      style={{left:x(mark.x), top:y(mark.z)}} title={mark.result} aria-label={mark.result}>
      {mark.result === 'heard' ? '✓' : mark.result === 'weak' ? '~' : '×'}
    </span>)}
    {cursor && action && <span className="acoustic-crosshair" style={{left:cursor[0], top:cursor[1]}} />}
  </div>
}
