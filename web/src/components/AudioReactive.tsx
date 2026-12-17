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
  settings: Partial<StudioSettings>
  apiPost: {
    (url: '/api/settings', body: Partial<StudioSettings>): Promise<{ settings: StudioSettings }>
    (url: '/api/audio-reactive', body: unknown): Promise<AudioStatus>
  }
  onSettings: (settings: Partial<StudioSettings>) => void
}

const channels = [
  ['audio_pulse', 'Pulse', 'Movement on the beat'],
  ['audio_flow', 'Flow', 'Slow swells across phrases'],
  ['audio_shimmer', 'Shimmer', 'Fine detail on high notes'],
] as const

function AudioSlider({ label, value, trim = false, channel, hint, disabled, save }: {
  label: string
  value: number
  trim?: boolean
  channel?: string
  hint?: string
  disabled?: boolean
  save: (next: number) => Promise<void>
}) {
  // Hold the local value through status polls until a drag settles and saves.
  const [draft, setDraft] = useState<number | null>(null)
  const timer = useRef<number>()
  useEffect(() => () => window.clearTimeout(timer.current), [])
  // Commit on release before a quick panel close or Reset mix can lose the edit.
  const commit = async (next: number) => {
    if (timer.current === undefined) return
    window.clearTimeout(timer.current)
    timer.current = undefined
    await save(next)
    setDraft(value => value === next ? null : value)
  }
  const current = draft ?? value
  const display = trim ? `${current > 0 ? '+' : ''}${current} ms` : `${current}%`
  return (
    <label className={trim ? 'slider-row' : 'audio-slider'} data-channel={channel} title={hint}>
      <span>{label}{channel && <i aria-hidden="true" />}</span>
      <strong>{display}</strong>
      <input
        type="range" min={trim ? -500 : 0} max={trim ? 500 : channel ? 200 : 100} value={current} disabled={disabled}
        aria-label={label} aria-valuetext={display} aria-description={hint}
        onPointerUp={e => void commit(e.currentTarget.valueAsNumber)}
        onKeyUp={e => void commit(e.currentTarget.valueAsNumber)}
        onChange={(e) => {
          const next = e.target.valueAsNumber
          setDraft(next)
          window.clearTimeout(timer.current)
          timer.current = window.setTimeout(() => void commit(next), 150)
        }}
      />
    </label>
  )
}

export function AudioReactive({ scope, settings, apiPost, onSettings }: Props) {
  const { audio_enabled: enabled = false, audio_strength: strength = 0.5, audio_sensitivity: sensitivity = 0.5 } = settings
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
      {!enabled && <div className="tiny muted">Play music in any app on the host Mac. Studio follows its default output.</div>}
      {enabled && !offline && (
        <>
          {hasOutput ? (
            <div className="audio-scope">
              <div className="groups-head">
                <strong>{audio.name} <span className="tiny muted audio-transport">{audio.transport}</span></strong>
                <strong className="audio-bpm" title="Estimated tempo">— BPM</strong>
              </div>
              <canvas ref={scope} width={600} height={144} role="meter" aria-label="Output signal"
                aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(audio.level * 100)} />
              <div className="tiny groups-head">
                <span className="audio-beat">● Beat</span>
                <span>│ Speaker now</span>
                <span className="audio-lights">┊ Light target <span>{audio.trim_ms > 0 ? '+' : ''}{audio.trim_ms} ms</span></span>
              </div>
            </div>
          ) : !warning && <span role="status">Connecting to the default output. Allow System Audio Recording on the host Mac if prompted.</span>}
          <div>
            <AudioSlider label="Strength" value={Math.round(strength * 100)} save={(n) => update({ audio_strength: n / 100 })} />
            {settings.audio_sensitivity != null && (
              <>
                <AudioSlider label="Sensitivity" value={Math.round(sensitivity * 100)} save={(n) => update({ audio_sensitivity: n / 100 })} />
                <div className="tiny muted">Raise sensitivity to catch quieter beats.</div>
              </>
            )}
          </div>
          {settings.audio_pulse != null && (
            <div className="audio-mix">
              <div className="groups-head">
                <span className="section-label">Motion mix</span>
                <button
                  className="mini-btn" disabled={saving}
                  onKeyDown={(e) => { if (e.key === ' ') e.stopPropagation() }}
                  onClick={() => void update({ audio_pulse: 1, audio_flow: 1, audio_shimmer: 1 })}
                >
                  Reset mix
                </button>
              </div>
              {channels.map(([key, label, hint]) => (
                <AudioSlider key={key} channel={key} label={label} hint={hint}
                  value={Math.round((settings[key] ?? 1) * 100)} save={(n) => update({ [key]: n / 100 })} />
              ))}
            </div>
          )}
          {hasOutput && (
            <>
              <div className="groups-head audio-sync">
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
              <div>
                <AudioSlider key={audio.uid} label="Fine adjustment" trim disabled={calibrating}
                  value={audio.trim_ms} save={(trim_ms) => update({ trim_ms })} />
                <div className="tiny muted groups-head"><span>Lights earlier</span><span>Lights later</span></div>
              </div>
              {audio.limited && !warning && <div className="warn-box">The lights can’t respond any earlier on this output.</div>}
            </>
          )}
        </>
      )}
      {warning && <div className="warn-box" role="alert">{warning}</div>}
    </section>
  )
}
