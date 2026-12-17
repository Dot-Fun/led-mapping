import { useEffect, useRef, useState } from 'react'
import type { StudioSettings } from '../types'

interface AudioStatus {
  uid: string
  name: string
  transport: string
  status: 'off' | 'starting' | 'listening' | 'calibrating' | 'error'
  level: number
  latency_ms: number
  measured_ms: number | null
  trim_ms: number
  calibrated_at: string | null
  limited: boolean
  error: string | null
}

interface Props {
  scope: React.RefObject<HTMLCanvasElement>
  enabled: boolean
  strength: number
  apiPost: {
    (url: '/api/settings', body: Partial<StudioSettings>): Promise<{ settings: StudioSettings }>
    (url: '/api/audio-reactive', body: unknown): Promise<AudioStatus>
  }
  onSettings: (settings: Partial<StudioSettings>) => void
}

function AudioSlider({ label, value, trim = false, disabled, save }: {
  label: string
  value: number
  trim?: boolean
  disabled?: boolean
  save: (next: number) => Promise<void>
}) {
  // Hold the local value through status polls until a drag settles and saves.
  const [draft, setDraft] = useState<number | null>(null)
  const timer = useRef<number>()
  useEffect(() => () => window.clearTimeout(timer.current), [])
  const current = draft ?? value
  const display = trim ? `${current > 0 ? '+' : ''}${current} ms` : `${current}%`
  return (
    <label className="slider-row">
      <span>{label}</span>
      <strong>{display}</strong>
      <input
        type="range" min={trim ? -500 : 0} max={trim ? 500 : 100} value={current} disabled={disabled}
        aria-label={label} aria-valuetext={display}
        onChange={(e) => {
          const next = e.target.valueAsNumber
          setDraft(next)
          window.clearTimeout(timer.current)
          const id = window.setTimeout(async () => {
            await save(next)
            if (timer.current === id) setDraft(null)
          }, 150)
          timer.current = id
        }}
      />
    </label>
  )
}

export function AudioReactive({ scope, enabled, strength, apiPost, onSettings }: Props) {
  const [audio, setAudio] = useState<AudioStatus | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [offline, setOffline] = useState(false)

  useEffect(() => {
    if (!enabled || saving) return
    let stopped = false
    let timer: number
    const poll = async () => {
      try {
        const res = await fetch('/api/audio-reactive')
        if (!res.ok) throw new Error()
        const data = await res.json()
        if (!stopped) {
          setAudio(data)
          setOffline(false)
        }
      } catch {
        if (!stopped) setOffline(true)
      }
      if (!stopped) timer = window.setTimeout(poll, 350)
    }
    void poll()
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [enabled, saving])

  const update = async (patch: Partial<StudioSettings> | { calibrate: true } | { trim_ms: number }) => {
    setSaving(true)
    setError('')
    try {
      if ('trim_ms' in patch || 'calibrate' in patch) {
        setAudio(await apiPost('/api/audio-reactive', { uid: audio?.uid, ...patch }))
      } else {
        const result = await apiPost('/api/settings', patch)
        onSettings(result.settings)
        if (patch.audio_enabled === false) setAudio(null)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save audio settings.')
    } finally {
      setSaving(false)
    }
  }

  const calibrating = audio?.status === 'calibrating'
  const hasOutput = audio?.uid && (calibrating || audio.status === 'listening')
  const warning = error || (enabled && (offline ? 'Audio status unavailable. Retrying…' : audio?.error))
  return (
    <section className="card-block audio-reactive" aria-label="Audio Reactive">
      <label className="check-row">
        <input
          type="checkbox" role="switch" checked={enabled} disabled={saving}
          onChange={(e) => void update({ audio_enabled: e.target.checked })}
        />
        <strong>Audio Reactive</strong>
        <span className="tiny muted">All modes</span>
      </label>
      <div className="tiny muted">Play music in any app on the host Mac. Studio follows its default output.</div>
      {enabled && !offline && (
        <>
          {hasOutput ? (
            <>
              <div className="groups-head">
                <strong>{audio.name}</strong>
                <span className="tiny muted audio-transport">{audio.transport}</span>
              </div>
              <div className="audio-scope">
                <canvas ref={scope} width={600} height={144} role="meter" aria-label="Output signal"
                  aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(audio.level * 100)} />
                <div className="tiny groups-head">
                  <span className="audio-beat">● Beat</span>
                  <span>│ Speaker now</span>
                  <span className="audio-lights">┊ Light target {audio.trim_ms > 0 ? '+' : ''}{audio.trim_ms} ms</span>
                </div>
              </div>
            </>
          ) : !warning && <span role="status">Connecting to the default output. Allow System Audio Recording on the host Mac if prompted.</span>}
          <AudioSlider label="Strength" value={Math.round(strength * 100)} save={(n) => update({ audio_strength: n / 100 })} />
          {hasOutput && (
            <>
              <div className="groups-head">
                <div>
                  {audio.measured_ms == null ? 'Estimated' : 'Measured'} delay{' '}
                  <strong>{Math.round(audio.measured_ms ?? audio.latency_ms)} ms</strong>
                  {audio.calibrated_at && (
                    <div className="tiny muted">{new Date(audio.calibrated_at).toLocaleString()}</div>
                  )}
                </div>
                <button
                  className="mini-btn" disabled={saving || audio.status !== 'listening'}
                  onKeyDown={(e) => { if (e.key === ' ') e.stopPropagation() }}
                  onClick={() => void update({ calibrate: true })}
                >
                  {calibrating ? 'Calibrating…' : audio.measured_ms == null ? 'Calibrate Sync' : 'Re-sync'}
                </button>
              </div>
              <div className="tiny muted" role="status">
                {calibrating
                  ? 'Keep the music playing while the Mac listens…'
                  : 'Sync listens through the Mac’s microphone for 8 seconds while music plays.'}
              </div>
              <AudioSlider key={audio.uid} label="Fine adjustment" trim disabled={calibrating}
                value={audio.trim_ms} save={(trim_ms) => update({ trim_ms })} />
              <div className="tiny muted groups-head"><span>Lights earlier</span><span>Lights later</span></div>
              {audio.limited && !warning && <div className="warn-box">The lights can’t respond any earlier on this output.</div>}
            </>
          )}
        </>
      )}
      {warning && <div className="warn-box" role="alert">{warning}</div>}
    </section>
  )
}
