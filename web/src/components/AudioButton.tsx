import { useEffect, useRef } from 'react'

type Sample = [seconds: number, volume: number, beat: number, treble: number]
type Frame = { uid: string; now: number; delay_ms: number; trim_ms: number; samples: Sample[] }

function draw(canvas: HTMLCanvasElement, history: Sample[], heard: number, trim: number, mini: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const { width, height } = canvas
  const mid = height / 2
  const cursor = mini ? width : width * 0.75
  const scale = width / (mini ? 0.72 : 2.4)
  let pulse = 0
  ctx.clearRect(0, 0, width, height)
  ctx.fillStyle = '#fffbed33'
  ctx.fillRect(0, mid - 1, width, 2)
  // The speaker cursor is fixed. Upcoming peaks enter from the right and reach the light target later for positive trim.
  for (let i = history.length - 1; i >= 0; i--) {
    const [time, level, beat, treble] = history[i]
    const x = cursor + (time - heard) * scale
    if (x < 0) break
    if (x > width) continue
    const h = mid * Math.min(0.92, level * 0.78 + treble * 0.14)
    ctx.fillStyle = x > cursor ? '#ff865980' : '#ff8659'
    ctx.fillRect(x, mid - h, mini ? 1.6 : 2, 2 * h)
    if (beat > 0) {
      ctx.fillStyle = '#e9cf77'
      ctx.fillRect(x - 1, 6, mini ? 3 : 4, height - 12)
      // Hold for 50 ms at Speaker now, then fade before the next kick.
      const age = heard - time
      if (age >= 0 && age < 0.21) pulse = Math.min(1, (0.21 - age) / 0.16) ** 2
    }
  }
  if (mini) return
  canvas.parentElement!.style.setProperty('--beat', pulse.toFixed(2))
  ctx.fillStyle = '#fffbed'
  ctx.fillRect(cursor - 2, 0, 4, height)
  ctx.fillStyle = '#63e3d5'
  const lights = cursor - trim * scale / 1000
  for (let y = 0; y < height; y += 14) ctx.fillRect(lights - 2, y, 4, 8)
}

interface Props {
  enabled: boolean
  scope: React.RefObject<HTMLCanvasElement>
  open: () => void
}

export function AudioButton({ enabled, scope, open }: Props) {
  const mini = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (!enabled) return
    let socket: WebSocket
    let retry: number
    let pingTimer: number
    let animation: number
    let frame: Frame | undefined
    let history: Sample[] = []
    let offset = 0
    let lastArrival = 0

    const paint = () => {
      const now = performance.now() / 1000
      const live = frame && now - lastArrival < 0.5
      const heard = now + offset - (frame?.delay_ms ?? 0) / 1000
      const samples = live ? history : []
      if (mini.current) draw(mini.current, samples, heard, 0, true)
      if (scope.current) {
        draw(scope.current, samples, heard, frame?.trim_ms ?? 0, false)
        const panel = scope.current.parentElement!
        const signal = !live ? 'Connecting…' : samples.some(([t, level]) =>
          t <= heard && t > heard - 1.8 && level > 0.005) ? '' : 'Waiting for sound'
        if (panel.dataset.signal !== signal) panel.dataset.signal = signal
      }
      animation = requestAnimationFrame(paint)
    }

    const connect = () => {
      socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/audio`)
      let sent = 0
      let best = Infinity
      const ping = () => {
        if (socket.readyState !== WebSocket.OPEN) return
        sent = performance.now() / 1000
        socket.send('ping')
      }
      socket.onopen = () => {
        ping()
        pingTimer = window.setInterval(ping, 5000)
      }
      socket.onmessage = ({ data }) => {
        const arrived = performance.now() / 1000
        const msg: Frame | { pong: true; now: number } = JSON.parse(data)
        if ('pong' in msg) {
          // Use the quickest round trip to reduce bias from network queues.
          if (arrived - sent < best) {
            best = arrived - sent
            offset = msg.now - (sent + arrived) / 2
          }
          return
        }
        if (best === Infinity) offset = msg.now - arrived
        if (frame?.uid !== msg.uid) history = []
        history.push(...msg.samples)
        while (history.length && history[0][0] < msg.now - 4) history.shift()
        frame = msg
        lastArrival = arrived
      }
      socket.onclose = () => {
        frame = undefined
        window.clearInterval(pingTimer)
        retry = window.setTimeout(connect, 1500)
      }
    }
    connect()
    paint()
    return () => {
      cancelAnimationFrame(animation)
      window.clearInterval(pingTimer)
      window.clearTimeout(retry)
      socket.onclose = null
      socket.close()
    }
  }, [enabled, scope])

  return (
    <button className={`hud-audio ${enabled ? 'enabled' : ''}`} onClick={open}
      onKeyDown={(e) => { if (e.key === ' ') e.stopPropagation() }}
      title="Audio Reactive · Strength and speaker sync">
      Audio
      {enabled ? <canvas ref={mini} width={100} height={40} aria-hidden="true" /> : <span>Off</span>}
    </button>
  )
}
