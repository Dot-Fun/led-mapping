import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { FieldButton, FieldPanel, useField } from './components/AcousticField'
import { AudioReactive } from './components/AudioReactive'
import { AudioButton } from './components/AudioButton'
import { CameraPreview } from './components/CameraPreview'
import { DotfunLogo } from './components/DotfunLogo'
import { Viewport3D, type CaptureToolMode, type CaptureToolState } from './components/Viewport3D'
import type {
  CameraNode,
  EffectMeta,
  EffectState,
  LEDGroup,
  MappedLED3D,
  PinTrimPreview,
  ProjectData,
  ProjectSummary,
  SolvedCameraPose,
  StudioSettings,
  WLEDController,
  WLEDDiagnostics,
} from './types'
import { playEasterEgg, playLedPing, playLevelSnap, playScanComplete, playScanStarted } from './utils/sound'

type DrawerMode = 'field' | 'effects' | 'scan' | 'cameras' | 'controllers' | 'closed'

interface CmdItem {
  id: string
  group: string
  label: string
  hint?: string
  action: () => void | Promise<void>
}

const DOTFUN_MOTTOS = [
  'Run Good · Look Good · Feel Good.',
  'No Smoke, No Mirrors. Just real 3D coordinates.',
  'Fluff Free, Fun Forward. Now go light up the woods.',
  'Human first. Photons second.',
]

const SPARK_VECTORS = [
  { sx: '-44px', sy: '-32px', color: '#ff3c00' },
  { sx: '-24px', sy: '-46px', color: '#e9cf77' },
  { sx: '0px', sy: '-52px', color: '#fffbed' },
  { sx: '26px', sy: '-44px', color: '#ff3c00' },
  { sx: '46px', sy: '-28px', color: '#e9cf77' },
  { sx: '48px', sy: '14px', color: '#ff3c00' },
  { sx: '26px', sy: '38px', color: '#e9cf77' },
  { sx: '-18px', sy: '40px', color: '#fffbed' },
  { sx: '-46px', sy: '16px', color: '#ff3c00' },
  { sx: '-36px', sy: '-10px', color: '#e9cf77' },
]

export default function App() {
  const [drawer, setDrawer] = useState<DrawerMode>(() => {
    try {
      const saved = localStorage.getItem('dotfun_ledmap_drawer')
      if (saved === 'effects' || saved === 'scan' || saved === 'cameras' || saved === 'controllers' || saved === 'closed') {
        return saved
      }
    } catch {
      // ignore
    }
    return 'effects'
  })
  const [showPip, setShowPip] = useState(true)
  const [autoPausePip, setAutoPausePip] = useState(true)
  const [cmdOpen, setCmdOpen] = useState(false)
  const [cmdQuery, setCmdQuery] = useState('')
  const [qrOpen, setQrOpen] = useState(false)
  const [qrLoading, setQrLoading] = useState(false)
  const [installUrls, setInstallUrls] = useState<Array<{ label: string; ip: string; url: string }>>([])
  const [scenes, setScenes] = useState<ProjectSummary[]>([])
  const [scenesOpen, setScenesOpen] = useState(false)
  const [newSceneName, setNewSceneName] = useState('')
  const [sceneBusy, setSceneBusy] = useState(false)
  const [trimOpen, setTrimOpen] = useState(false)
  const [trimLoading, setTrimLoading] = useState(false)
  const [trimApplying, setTrimApplying] = useState(false)
  const [trimPreview, setTrimPreview] = useState<PinTrimPreview | null>(null)
  const [trimEdits, setTrimEdits] = useState<Record<string, number[]>>({})

  const [controllers, setControllers] = useState<WLEDController[]>([])
  const [wledWatching, setWledWatching] = useState(true)
  const [showPlanes, setShowPlanes] = useState(false)
  const [planePresetName, setPlanePresetName] = useState('')
  const [planeSaving, setPlaneSaving] = useState(false)
  const [groups, setGroups] = useState<LEDGroup[]>([])
  const [selectedGroupId, setSelectedGroupId] = useState<string | null>(null)
  const [editingGroupId, setEditingGroupId] = useState<string | null>(null)
  const [newGroupName, setNewGroupName] = useState('')
  const [captureMode, setCaptureMode] = useState<CaptureToolMode>('orbit')
  const [brushRadiusPx, setBrushRadiusPx] = useState(48)
  const [groupPreviewMode, setGroupPreviewMode] = useState<'' | 'paint' | 'planes'>('')
  const groupPatchTimerRef = useRef<number | null>(null)
  const groupPatchPendingRef = useRef<Record<string, Partial<LEDGroup> & { clear_shape?: boolean; capture_from_shape?: boolean }>>({})
  const [wledDiags, setWledDiags] = useState<Record<string, WLEDDiagnostics>>({})
  const [diagLoading, setDiagLoading] = useState(false)
  const [optimizingId, setOptimizingId] = useState<string | null>(null)
  const [uploading2dId, setUploading2dId] = useState<string | null>(null)
  const [cameras, setCameras] = useState<CameraNode[]>([])
  const [project, setProject] = useState<ProjectData | null>(null)
  const [effects, setEffects] = useState<EffectMeta[]>([])
  const [effState, setEffState] = useState<EffectState | null>(null)
  const liveRgbRef = useRef<Uint8Array | null>(null)
  const liveRgbListenersRef = useRef<Set<(rgb: Uint8Array) => void>>(new Set())
  const subscribeLiveRgb = useCallback((fn: (rgb: Uint8Array) => void) => {
    liveRgbListenersRef.current.add(fn)
    return () => {
      liveRgbListenersRef.current.delete(fn)
    }
  }, [])
  const pendingEffectPatchRef = useRef<Record<string, unknown> | null>(null)
  const effectFlushTimerRef = useRef<number | null>(null)
  const effectInFlightRef = useRef<boolean>(false)

  const [scanMsg, setScanMsg] = useState<string>('')
  const [scanPct, setScanPct] = useState<number>(0)
  const [scanning, setScanning] = useState(false)
  const [walkAround, setWalkAround] = useState(false)
  const [walkIntervalSec, setWalkIntervalSec] = useState(8)
  const [walkCountdown, setWalkCountdown] = useState(0)
  const [scanMode, setScanMode] = useState<'ternary_ecc' | 'patch_update' | 'delta_ternary' | 'sequential'>('ternary_ecc')
  const [brightness, setBrightness] = useState(140)
  const [settleMs, setSettleMs] = useState(110)
  const [diffusedRecovery, setDiffusedRecovery] = useState(false)
  const [simulationMode, setSimulationMode] = useState(false)
  const [audioSettings, setAudioSettings] = useState<Partial<StudioSettings>>({})
  const audioEnabled = audioSettings.audio_enabled ?? false
  const fieldOpen = drawer === 'field'
  const field = useField(fieldOpen, project?.name)
  const audioScope = useRef<HTMLCanvasElement>(null)
  const drawerBody = useRef<HTMLDivElement>(null)
  const [nightMode, setNightMode] = useState(false)
  const [ledSize, setLedSize] = useState(0.045)
  const [recordingClip, setRecordingClip] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const [exportIncludeRounds, setExportIncludeRounds] = useState(false)
  const [codeEditor, setCodeEditor] = useState<{
    effectId: string
    filename: string
    scope: string
    path: string
    code: string
    dirty: boolean
    saving: boolean
    error: string | null
  } | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const sceneFileInputRef = useRef<HTMLInputElement | null>(null)
  const modeFileInputRef = useRef<HTMLInputElement | null>(null)

  const [selectedLed, setSelectedLed] = useState<MappedLED3D | null>(null)
  const [selectedCamera, setSelectedCamera] = useState<SolvedCameraPose | null>(null)
  const [deletingCamView, setDeletingCamView] = useState(false)
  const [colorMode, setColorMode] = useState<'live' | 'coverage' | 'controller'>('live')
  const [paintHolding, setPaintHolding] = useState(false)
  const [showCameras, setShowCameras] = useState(true)
  const [newWledIp, setNewWledIp] = useState('')
  const [newCamUrl, setNewCamUrl] = useState('')
  const [rotEuler, setRotEuler] = useState<[number, number, number]>([0, 0, 0])
  const [scaleM, setScaleM] = useState(1.0)
  const [toast, setToast] = useState<{ kind: 'info' | 'error' | 'celebrate'; text: string } | null>(null)
  const [sparkKey, setSparkKey] = useState<number>(0)
  const [brandSparkKey, setBrandSparkKey] = useState<number>(0)
  const [sfxEnabled, setSfxEnabled] = useState<boolean>(() => {
    try {
      return localStorage.getItem('dotfun_ledmap_sfx') !== 'off'
    } catch {
      return true
    }
  })

  const cmdInputRef = useRef<HTMLInputElement | null>(null)
  const brandClicksRef = useRef<number>(0)
  const mottoIdxRef = useRef<number>(0)
  const projectRevRef = useRef<number>(-1)
  const serverBootIdRef = useRef<string | null>(null)
  const sfxRef = useRef<boolean>(sfxEnabled)

  useEffect(() => {
    try {
      localStorage.setItem('dotfun_ledmap_drawer', drawer)
    } catch {
      // ignore
    }
  }, [drawer])

  useEffect(() => {
    sfxRef.current = sfxEnabled
    try {
      localStorage.setItem('dotfun_ledmap_sfx', sfxEnabled ? 'on' : 'off')
    } catch {
      // ignore
    }
  }, [sfxEnabled])

  // DevTools console easter egg for curious builders
  useEffect(() => {
    console.log(
      '%c dotfun %c 3D LED Mapping Studio — Run Good · Look Good · Feel Good · https://www.dotfun.co',
      'background:#ff3c00;color:#fffbed;font-weight:800;padding:3px 7px;border-radius:4px;',
      'color:#e9cf77;font-weight:600;padding:3px 4px;'
    )
  }, [])

  const notify = useCallback((kind: 'info' | 'error' | 'celebrate', text: string) => {
    setToast({ kind, text })
  }, [])

  const triggerCoverageSpark = useCallback(() => {
    setSparkKey((k) => k + 1)
  }, [])

  const handleBrandClick = useCallback(() => {
    brandClicksRef.current += 1
    if (brandClicksRef.current >= 5) {
      brandClicksRef.current = 0
      const motto = DOTFUN_MOTTOS[mottoIdxRef.current % DOTFUN_MOTTOS.length]
      mottoIdxRef.current += 1
      setBrandSparkKey((k) => k + 1)
      playEasterEgg(sfxRef.current)
      notify('celebrate', `dotfun — ${motto}`)
    }
  }, [notify])

  const applyStudioSettings = useCallback((s: Partial<StudioSettings> | null | undefined) => {
    if (!s) return
    if (s.color_mode) setColorMode(s.color_mode)
    if (typeof s.show_cameras === 'boolean') setShowCameras(s.show_cameras)
    if (typeof s.show_pip === 'boolean') setShowPip(s.show_pip)
    if (typeof s.auto_pause_pip === 'boolean') setAutoPausePip(s.auto_pause_pip)
    if (s.scan_mode) setScanMode(s.scan_mode)
    if (typeof s.scan_brightness === 'number') setBrightness(s.scan_brightness)
    if (typeof s.scan_settle_ms === 'number') setSettleMs(s.scan_settle_ms)
    if (typeof s.walk_interval_sec === 'number') setWalkIntervalSec(s.walk_interval_sec)
    if (typeof s.diffused_recovery === 'boolean') setDiffusedRecovery(s.diffused_recovery)
    if (typeof s.simulation_mode === 'boolean') setSimulationMode(s.simulation_mode)
    const audio = Object.entries(s).filter(([key]) => key.startsWith('audio_'))
    if (audio.length) setAudioSettings(previous => ({ ...previous, ...Object.fromEntries(audio) }))
  }, [])

  const patchStudioSettings = useCallback(
    async (patch: Partial<StudioSettings>) => {
      applyStudioSettings(patch)
      try {
        await fetch('/api/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(patch),
        })
      } catch {
        // ignore transient network errors
      }
    },
    [applyStudioSettings]
  )

  const refreshAll = useCallback(async () => {
    try {
      const [cRes, camRes, pRes, eRes, projListRes, setRes] = await Promise.all([
        fetch('/api/controllers').then((r) => r.json()),
        fetch('/api/cameras').then((r) => r.json()),
        fetch('/api/project').then((r) => r.json()),
        fetch('/api/effects').then((r) => r.json()),
        fetch('/api/projects').then((r) => r.json()).catch(() => ({ projects: [] })),
        fetch('/api/settings').then((r) => r.json()).catch(() => ({ settings: null })),
      ])
      setControllers(cRes.controllers || [])
      if (typeof cRes.watching === 'boolean') {
        setWledWatching(cRes.watching)
      }
      setCameras(camRes.cameras || [])
      if (Array.isArray(projListRes?.projects)) {
        setScenes(projListRes.projects)
      }
      if (setRes?.settings) {
        applyStudioSettings(setRes.settings)
      }
      const rev = typeof pRes.project_rev === 'number' ? pRes.project_rev : -1
      if (rev === -1 || rev !== projectRevRef.current) {
        projectRevRef.current = rev
        setProject(pRes.project || null)
        if (pRes.project?.map_3d) {
          setScaleM(pRes.project.map_3d.scale_meters_per_unit || 1.0)
          setRotEuler(pRes.project.map_3d.rotation_euler_deg || [0, 0, 0])
        }
      }
      const isScanning = Boolean(pRes.scanning)
      setScanning(isScanning)
      if (isScanning && pRes.scan_progress) {
        const sp = pRes.scan_progress
        const suffix = sp.stage === 'solving' || sp.stage === 'starting' ? '' : ` (${sp.step}/${sp.total})`
        setScanMsg(`${sp.message || 'Scanning...'}${suffix}`)
        setScanPct(typeof sp.pct === 'number' ? sp.pct : Math.round((sp.step / Math.max(1, sp.total)) * 100))
      } else if (!isScanning) {
        setScanMsg('')
        setScanPct(0)
      }
      setEffects(eRes.effects || [])
      setEffState(eRes.state || null)
    } catch (e) {
      notify('error', `Studio host offline: ${String(e)}`)
    }
  }, [applyStudioSettings, notify])

  useEffect(() => {
    refreshAll()
    // WebSocket pushes state_changed / scan_progress / scan_complete immediately;
    // keep a gentle 25s fallback poll for camera/controller heartbeats without thrashing CPU.
    const timer = setInterval(refreshAll, 25000)
    return () => clearInterval(timer)
  }, [refreshAll])

  // Auto-reconnecting WebSocket for live scan progress, cross-tab state sync, and 3D RGB mirror
  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    let ws: WebSocket | null = null
    let reconnectTimer: number | null = null
    let closed = false

    const applyProgress = (sp: { stage?: string; step?: number; total?: number; pct?: number; message?: string }) => {
      const step = sp.step ?? 0
      const total = Math.max(1, sp.total ?? 1)
      const suffix = sp.stage === 'solving' || sp.stage === 'starting' ? '' : ` (${step}/${total})`
      setScanMsg(`${sp.message || 'Scanning...'}${suffix}`)
      setScanPct(typeof sp.pct === 'number' ? sp.pct : Math.round((step / total) * 100))
      setScanning(true)
    }

    const connect = () => {
      if (closed) return
      ws = new WebSocket(`${proto}://${window.location.host}/ws`)
      ws.binaryType = 'arraybuffer'
      ws.onmessage = (ev) => {
        if (ev.data instanceof ArrayBuffer) {
          if (document.hidden) return
          const arr = new Uint8Array(ev.data)
          liveRgbRef.current = arr
          liveRgbListenersRef.current.forEach((fn) => fn(arr))
          return
        }
        try {
          const msg = JSON.parse(ev.data)
          if (msg.type === 'live_rgb' && msg.rgb_b64) {
            if (document.hidden) return
            const bin = atob(msg.rgb_b64)
            const arr = new Uint8Array(bin.length)
            for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i)
            liveRgbRef.current = arr
            liveRgbListenersRef.current.forEach((fn) => fn(arr))
          } else if (msg.type === 'effect_state' && msg.state) {
            if (!pendingEffectPatchRef.current && !effectInFlightRef.current) {
              setEffState(msg.state)
            }
          } else if (msg.type === 'ui_settings' && msg.settings) {
            applyStudioSettings(msg.settings)
          } else if (msg.type === 'sync_status') {
            if (typeof msg.server_boot_id === 'string' && msg.server_boot_id) {
              if (serverBootIdRef.current && serverBootIdRef.current !== msg.server_boot_id) {
                window.location.reload()
                return
              }
              serverBootIdRef.current = msg.server_boot_id
            }
            setPaintHolding(Boolean(msg.paint_holding))
            if (msg.scanning && msg.scan_progress) {
              applyProgress(msg.scan_progress)
            } else {
              setScanning(Boolean(msg.scanning))
              if (!msg.scanning) {
                setScanMsg('')
                setScanPct(0)
              }
            }
          } else if (msg.type === 'scan_progress') {
            if (msg.stage === 'starting') {
              playScanStarted(sfxRef.current)
            }
            applyProgress(msg)
          } else if (msg.type === 'scan_complete') {
            setScanMsg(`Round ${msg.round_id} stitched`)
            setScanPct(100)
            setScanning(false)
            playScanComplete(sfxRef.current)
            triggerCoverageSpark()
            notify('celebrate', `Round ${msg.round_id} stitched into the 3D map.`)
            refreshAll()
          } else if (msg.type === 'scan_failed') {
            setScanning(false)
            setScanMsg('')
            setScanPct(0)
            notify('error', `Scan failed: ${msg.message || 'Unknown error'}`)
            refreshAll()
          } else if (msg.type === 'wled_discovered') {
            const c = msg.controller
            const label = c?.name || msg.spoken || 'WLED'
            const ledsTxt = typeof c?.led_count === 'number' ? ` (${c.led_count} LEDs)` : ''
            notify('celebrate', `New WLED online: ${label}${ledsTxt}`)
            refreshAll()
          } else if (msg.type === 'wled_offline') {
            const c = msg.controller
            const label = c?.name || msg.spoken || 'WLED'
            notify('error', `WLED offline: ${label}`)
            refreshAll()
          } else if (msg.type === 'paint_state') {
            setPaintHolding(Boolean(msg.holding))
          } else if (msg.type === 'state_changed') {
            refreshAll()
          } else if (msg.type === 'cal_progress') {
            setScanMsg(msg.message)
          }
        } catch {
          // ignore
        }
      }
      ws.onclose = () => {
        if (!closed) {
          reconnectTimer = window.setTimeout(connect, 1500)
        }
      }
      ws.onerror = () => {
        ws?.close()
      }
    }

    connect()
    return () => {
      closed = true
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer)
      ws?.close()
    }
  }, [applyStudioSettings, notify, refreshAll, triggerCoverageSpark])

  const apiPost = useCallback(
    async (url: string, body?: unknown) => {
      const r = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: body !== undefined ? JSON.stringify(body) : undefined,
      })
      const data = await r.json().catch(() => ({}))
      if (!r.ok) {
        notify('error', data.detail || `Request failed (${r.status})`)
        throw new Error(data.detail || 'Request failed')
      }
      return data
    },
    [notify]
  )

  const deleteController = async (id: string, name: string, inScene: boolean) => {
    const sceneNote = inScene ? ` It is also removed from scene "${project?.name}" (a backup of project.json is saved first).` : ''
    if (!window.confirm(`Delete "${name}" from Studio?${sceneNote} Add it again by IP to bring it back.`)) return
    const r = await fetch(`/api/controllers/${encodeURIComponent(id)}`, { method: 'DELETE' })
    const d = await r.json().catch(() => ({}))
    if (!r.ok) {
      notify('error', d.detail || `Delete failed (${r.status})`)
      return
    }
    projectRevRef.current = -1
    notify('info', d.summary_text || `Deleted ${name}.`)
    await refreshAll()
  }

  // Coalesce rapid slider drags so at most one /api/effects/update runs per ~65ms (zero HTTP storm)
  const queueEffectUpdate = useCallback(
    (patch: Record<string, unknown>) => {
      const cur = pendingEffectPatchRef.current || {}
      const mergedParams =
        patch.params && cur.params
          ? { ...(cur.params as Record<string, unknown>), ...(patch.params as Record<string, unknown>) }
          : patch.params ?? cur.params
      pendingEffectPatchRef.current = {
        ...cur,
        ...patch,
        ...(mergedParams !== undefined ? { params: mergedParams } : {}),
      }

      const flush = async () => {
        if (effectInFlightRef.current) {
          if (effectFlushTimerRef.current === null) {
            effectFlushTimerRef.current = window.setTimeout(() => {
              effectFlushTimerRef.current = null
              void flush()
            }, 65)
          }
          return
        }
        const payload = pendingEffectPatchRef.current
        if (!payload) return
        pendingEffectPatchRef.current = null
        effectInFlightRef.current = true
        try {
          const res = await apiPost('/api/effects/update', payload)
          if (res?.state && !pendingEffectPatchRef.current) {
            setEffState(res.state)
          }
        } catch {
          // error toast handled by apiPost
        } finally {
          effectInFlightRef.current = false
          if (pendingEffectPatchRef.current && effectFlushTimerRef.current === null) {
            effectFlushTimerRef.current = window.setTimeout(() => {
              effectFlushTimerRef.current = null
              void flush()
            }, 65)
          }
        }
      }

      if (effectFlushTimerRef.current === null && !effectInFlightRef.current) {
        void flush()
      } else if (effectFlushTimerRef.current === null) {
        effectFlushTimerRef.current = window.setTimeout(() => {
          effectFlushTimerRef.current = null
          void flush()
        }, 65)
      }
    },
    [apiPost]
  )

  const sceneLocked = Boolean(project?.locked)

  const handleStartScan = useCallback(async () => {
    if (scanning) return
    if (sceneLocked) {
      notify('error', `Scene "${project?.name || 'default'}" is locked — unlock it in the Scene Picker before scanning.`)
      return
    }
    setScanning(true)
    setScanPct(4)
    setScanMsg('Flashing GF(3) ternary codebook across the fleet...')
    try {
      await apiPost('/api/scan/start', {
        mode: scanMode,
        brightness,
        settle_ms: settleMs,
        diffused_recovery: diffusedRecovery,
      })
      await refreshAll()
    } catch {
      setScanning(false)
    }
  }, [apiPost, brightness, diffusedRecovery, notify, project?.name, refreshAll, scanMode, scanning, sceneLocked, settleMs])

  const handleCancelScan = useCallback(async () => {
    await apiPost('/api/scan/cancel').catch(() => {})
  }, [apiPost])

  const togglePlay = useCallback(async () => {
    if (effState?.running) {
      const res = await apiPost('/api/effects/stop?blackout=false')
      setEffState(res.state)
    } else {
      const res = await apiPost('/api/effects/start', {
        effect_id: effState?.effect_id || 'sweep_plane',
        brightness: effState?.brightness ?? 0.75,
      })
      setEffState(res.state)
      void patchStudioSettings({ color_mode: 'live' })
    }
  }, [apiPost, effState, patchStudioSettings])

  const handlePaintUnmapped = useCallback(async () => {
    if (paintHolding) {
      const res = await apiPost('/api/map/paint-coverage/stop')
      setPaintHolding(Boolean(res.holding))
      notify('info', res.summary_text || 'Paint Unmapped off.')
      return
    }
    const res = await apiPost('/api/map/paint-coverage')
    setPaintHolding(Boolean(res.holding))
    void patchStudioSettings({ color_mode: 'coverage' })
    notify('info', res.summary_text || 'Holding: RED unmapped · BLUE interpolated · measured OFF.')
  }, [apiPost, notify, paintHolding, patchStudioSettings])

  const handleLoadScene = useCallback(
    async (name: string) => {
      if (sceneBusy || scanning) return
      setSceneBusy(true)
      try {
        await apiPost(`/api/projects/${encodeURIComponent(name)}/load`)
        projectRevRef.current = -1
        setSelectedLed(null)
        setSelectedCamera(null)
        playLevelSnap(sfxRef.current)
        notify('info', `Loaded scene "${name}".`)
        await refreshAll()
      } finally {
        setSceneBusy(false)
      }
    },
    [apiPost, notify, refreshAll, scanning, sceneBusy]
  )

  const handleCycleScene = useCallback(
    async (delta: number) => {
      if (scenes.length <= 1 || sceneBusy || scanning) return
      const curIdx = scenes.findIndex((s) => s.name === project?.name)
      const nextIdx = curIdx >= 0 ? (curIdx + delta + scenes.length) % scenes.length : 0
      await handleLoadScene(scenes[nextIdx].name)
    },
    [handleLoadScene, project?.name, scanning, sceneBusy, scenes]
  )

  const handleCreateScene = useCallback(async () => {
    const clean = newSceneName.trim()
    if (!clean || sceneBusy || scanning) return
    setSceneBusy(true)
    try {
      const res = await apiPost('/api/projects', { name: clean })
      setNewSceneName('')
      setScenesOpen(false)
      projectRevRef.current = -1
      setSelectedLed(null)
      setSelectedCamera(null)
      playLevelSnap(sfxRef.current)
      notify('celebrate', `Created new scene "${res.active || clean}".`)
      await refreshAll()
    } finally {
      setSceneBusy(false)
    }
  }, [apiPost, newSceneName, notify, refreshAll, scanning, sceneBusy])

  const handleRenameScene = useCallback(
    async (oldName: string) => {
      if (sceneBusy || scanning) return
      const next = window.prompt(`Rename scene "${oldName}" to:`, oldName)?.trim()
      if (!next || next === oldName) return
      setSceneBusy(true)
      try {
        await apiPost(`/api/projects/${encodeURIComponent(oldName)}/rename`, { new_name: next })
        projectRevRef.current = -1
        notify('info', `Renamed "${oldName}" → "${next}".`)
        await refreshAll()
      } finally {
        setSceneBusy(false)
      }
    },
    [apiPost, notify, refreshAll, scanning, sceneBusy]
  )

  const handleDuplicateScene = useCallback(
    async (srcName: string) => {
      if (sceneBusy || scanning) return
      const next = window.prompt(`Duplicate "${srcName}" as:`, `${srcName}-copy`)?.trim()
      if (!next || next === srcName) return
      setSceneBusy(true)
      try {
        await apiPost(`/api/projects/${encodeURIComponent(srcName)}/duplicate`, { new_name: next })
        notify('celebrate', `Duplicated "${srcName}" → "${next}" (unlocked copy).`)
        await refreshAll()
      } finally {
        setSceneBusy(false)
      }
    },
    [apiPost, notify, refreshAll, scanning, sceneBusy]
  )

  const handleToggleLockScene = useCallback(
    async (name: string, nextLocked: boolean) => {
      if (sceneBusy || scanning) return
      setSceneBusy(true)
      try {
        await apiPost(`/api/projects/${encodeURIComponent(name)}/lock`, { locked: nextLocked })
        projectRevRef.current = -1
        if (nextLocked && name === project?.name) {
          setWalkAround(false)
        }
        notify('info', nextLocked ? `Locked scene "${name}" (scans disabled).` : `Unlocked scene "${name}".`)
        await refreshAll()
      } finally {
        setSceneBusy(false)
      }
    },
    [apiPost, notify, project?.name, refreshAll, scanning, sceneBusy]
  )

  const handleDeleteScene = useCallback(
    async (name: string) => {
      if (sceneBusy || scanning || scenes.length <= 1) return
      if (!window.confirm(`Delete scene "${name}" permanently?`)) return
      setSceneBusy(true)
      try {
        const r = await fetch(`/api/projects/${encodeURIComponent(name)}`, { method: 'DELETE' })
        const d = await r.json().catch(() => ({}))
        if (!r.ok) {
          notify('error', d.detail || `Delete failed (${r.status})`)
          return
        }
        projectRevRef.current = -1
        notify('info', `Deleted scene "${name}".`)
        await refreshAll()
      } finally {
        setSceneBusy(false)
      }
    },
    [notify, refreshAll, scanning, sceneBusy, scenes.length]
  )

  const openTrimModal = useCallback(async () => {
    setTrimOpen(true)
    setTrimLoading(true)
    try {
      const r = await fetch('/api/controllers/pin-trim-preview')
      const data: PinTrimPreview = await r.json()
      setTrimPreview(data)
      const initEdits: Record<string, number[]> = {}
      for (const c of data.controllers || []) {
        if (c.reachable && c.can_trim && c.buses) {
          initEdits[c.controller_id] = c.buses.map((b) => b.suggested_len)
        }
      }
      setTrimEdits(initEdits)
    } catch (e) {
      notify('error', `Failed to analyze WLED pins: ${String(e)}`)
    } finally {
      setTrimLoading(false)
    }
  }, [notify])

  const handleApplyPinTrim = useCallback(async () => {
    if (trimApplying || Object.keys(trimEdits).length === 0) return
    setTrimApplying(true)
    try {
      const res = await apiPost('/api/controllers/trim-pins', { targets: trimEdits })
      playLevelSnap(sfxRef.current)
      notify('celebrate', res.summary_text || 'Trimmed WLED pins & remapped 3D scene.')
      setTrimOpen(false)
      projectRevRef.current = -1
      await refreshAll()
    } finally {
      setTrimApplying(false)
    }
  }, [apiPost, notify, refreshAll, trimApplying, trimEdits])

  // Hands-Free Walk-Around Refine Loop: move a phone around -> auto-scans every N seconds & paints heatmap
  useEffect(() => {
    if (!walkAround || sceneLocked) {
      if (sceneLocked && walkAround) setWalkAround(false)
      setWalkCountdown(0)
      return
    }
    let remaining = walkIntervalSec
    setWalkCountdown(remaining)
    const tick = setInterval(async () => {
      if (scanning || sceneLocked) return
      remaining -= 1
      setWalkCountdown(Math.max(0, remaining))
      if (remaining <= 0) {
        remaining = walkIntervalSec
        setWalkCountdown(remaining)
        try {
          await handleStartScan()
          await apiPost('/api/map/paint-coverage')
        } catch {
          // keep running or let user toggle off
        }
      }
    }, 1000)
    return () => clearInterval(tick)
  }, [apiPost, handleStartScan, scanning, sceneLocked, walkAround, walkIntervalSec])

  const handleSelectCamera = useCallback((cam: SolvedCameraPose) => {
    setSelectedLed(null)
    setSelectedCamera(cam)
    playLedPing(sfxRef.current)
  }, [])

  const handleDeleteSelectedCamera = useCallback(async () => {
    if (!selectedCamera || deletingCamView) return
    setDeletingCamView(true)
    try {
      const url = `/api/rounds/${encodeURIComponent(selectedCamera.round_id)}/views/${encodeURIComponent(selectedCamera.camera_id)}`
      const r = await fetch(url, { method: 'DELETE' })
      const d = await r.json().catch(() => ({}))
      if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`)
      playLevelSnap(sfxRef.current)
      notify('info', d.summary_text || `Deleted ${selectedCamera.camera_name} from ${selectedCamera.round_id} and re-solved.`)
      setSelectedCamera(null)
      await refreshAll()
    } catch (e) {
      notify('error', `Delete camera shot failed: ${(e as Error).message}`)
    } finally {
      setDeletingCamView(false)
    }
  }, [deletingCamView, notify, refreshAll, selectedCamera])

  const handleLockAllCams = useCallback(async () => {
    await apiPost('/api/cameras/lock-all')
    playLevelSnap(sfxRef.current)
    notify('info', 'Locked exposure, white balance, and focus across active cameras.')
    await refreshAll()
  }, [apiPost, notify, refreshAll])

  const handleToggleShowCameras = useCallback(() => {
    const next = !showCameras
    if (!next) setSelectedCamera(null)
    void patchStudioSettings({ show_cameras: next })
  }, [patchStudioSettings, showCameras])

  const handleSelectLed = useCallback(async (led: MappedLED3D) => {
    setSelectedCamera(null)
    setSelectedLed(led)
    playLedPing(sfxRef.current)
    try {
      await fetch('/api/map/blink-led', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ global_id: led.global_id, duration_ms: 900 }),
      })
    } catch {
      // ignore
    }
  }, [])

  // Global keyboard shortcuts (field-friendly zero-mouse workflow)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setCmdOpen((v) => !v)
        setCmdQuery('')
        setTimeout(() => cmdInputRef.current?.focus(), 20)
        return
      }
      if (e.key === 'Escape' && cmdOpen) {
        setCmdOpen(false)
        return
      }
      if (e.key === 'Escape' && qrOpen) {
        setQrOpen(false)
        return
      }
      if (e.key === 'Escape' && scenesOpen) {
        setScenesOpen(false)
        return
      }
      if (e.key === 'Escape' && trimOpen) {
        setTrimOpen(false)
        return
      }
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || cmdOpen) return
      if (e.key === 'Escape' && fieldOpen) {
        setDrawer('effects')
      } else if (e.key === ' ' && tag !== 'BUTTON') {
        e.preventDefault()
        togglePlay()
      } else if (e.key.toLowerCase() === 's') {
        handleStartScan()
      } else if (e.key.toLowerCase() === 'p') {
        handlePaintUnmapped()
      } else if (e.key.toLowerCase() === 'l') {
        handleLockAllCams()
      } else if (e.key.toLowerCase() === 'c') {
        handleToggleShowCameras()
      } else if (e.key === '1') {
        setDrawer('effects')
      } else if (e.key === '2') {
        setDrawer('scan')
      } else if (e.key === '3') {
        setDrawer('cameras')
      } else if (e.key === '4') {
        setDrawer('controllers')
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [fieldOpen, cmdOpen, handleLockAllCams, handlePaintUnmapped, handleStartScan, handleToggleShowCameras, qrOpen, scenesOpen, togglePlay, trimOpen])

  const loadInstallUrls = useCallback(async () => {
    setQrLoading(true)
    try {
      const r = await fetch('/api/install-urls')
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      const data = await r.json()
      setInstallUrls(data.urls || [])
    } catch {
      setTimeout(async () => {
        try {
          const r2 = await fetch('/api/install-urls')
          if (r2.ok) {
            const d2 = await r2.json()
            setInstallUrls(d2.urls || [])
          }
        } catch {
          // ignore
        } finally {
          setQrLoading(false)
        }
      }, 600)
      return
    }
    setQrLoading(false)
  }, [])

  useEffect(() => {
    loadInstallUrls()
  }, [loadInstallUrls])

  const loadWledDiagnostics = useCallback(async () => {
    setDiagLoading(true)
    try {
      const r = await fetch('/api/controllers/diagnostics')
      if (r.ok) {
        const data = await r.json()
        const map: Record<string, WLEDDiagnostics> = {}
        for (const d of data.diagnostics || []) {
          map[d.id] = d
        }
        setWledDiags(map)
      }
    } catch {
      // ignore
    } finally {
      setDiagLoading(false)
    }
  }, [])

  useEffect(() => {
    if (drawer === 'controllers') {
      loadWledDiagnostics()
    }
  }, [drawer, loadWledDiagnostics])

  useEffect(() => {
    loadWledDiagnostics()
  }, [loadWledDiagnostics])

  const handleOptimizeOne = useCallback(async (c: WLEDController) => {
    setOptimizingId(c.id)
    try {
      const res = await apiPost(`/api/controllers/${encodeURIComponent(c.id)}/optimize`)
      if (res.diagnostics) {
        setWledDiags((prev) => ({ ...prev, [c.id]: res.diagnostics }))
      }
      playLevelSnap(sfxRef.current)
      notify('celebrate', `Optimized ${c.name} for low-latency DDP.`)
    } finally {
      setOptimizingId(null)
    }
  }, [apiPost, notify])

  const handleOptimizeAll = useCallback(async () => {
    setOptimizingId('__all__')
    try {
      const res = await apiPost('/api/controllers/optimize-all')
      const map: Record<string, WLEDDiagnostics> = {}
      for (const d of res.diagnostics || []) {
        map[d.id] = d
      }
      setWledDiags(map)
      playLevelSnap(sfxRef.current)
      notify(
        'celebrate',
        res.tuned_count > 0
          ? `Optimized ${res.tuned_count} WLED controller${res.tuned_count === 1 ? '' : 's'} for low-latency DDP.`
          : 'All reachable WLED controllers are already optimized.'
      )
    } finally {
      setOptimizingId(null)
    }
  }, [apiPost, notify])

  const handleUpload2dMap = useCallback(async (c: WLEDController) => {
    setUploading2dId(c.id)
    try {
      const res = await apiPost(`/api/controllers/${encodeURIComponent(c.id)}/upload-ledmap2d`)
      playLevelSnap(sfxRef.current)
      notify(
        'celebrate',
        `Pushed ${res.width}×${res.height} 2D ledmap.json to ${c.name} (${res.mapped_count} LEDs). Live 3D DDP still takes over whenever Studio plays.`
      )
    } finally {
      setUploading2dId(null)
    }
  }, [apiPost, notify])

  const openQrModal = useCallback(() => {
    setQrOpen(true)
    loadInstallUrls()
  }, [loadInstallUrls])

  const commands = useMemo<CmdItem[]>(() => {
    const base: CmdItem[] = [
      { id: 'qr', group: 'Fleet', label: 'Add Phone — iPhone or Android (Show Install QR Code)', action: openQrModal },
      { id: 'scan', group: 'Field Actions', label: 'Run Multi-Camera Scan Round', hint: 'S', action: handleStartScan },
      { id: 'paint', group: 'Field Actions', label: 'Paint Unmapped Physical LEDs (Red = Unmapped, Blue = Interpolated, Measured = Off)', hint: 'P', action: handlePaintUnmapped },
      { id: 'lock', group: 'Field Actions', label: 'Lock All Camera Exposures for LEDs', hint: 'L', action: handleLockAllCams },
      { id: 'play', group: 'Playback', label: effState?.running ? 'Stop DDP 3D Stream' : 'Start DDP 3D Stream', hint: 'Space', action: togglePlay },
      { id: 'pip', group: 'View', label: showPip ? 'Hide Live Camera PIP Tray' : 'Show Live Camera PIP Tray', action: () => setShowPip((v) => !v) },
      { id: 'sfx', group: 'View', label: sfxEnabled ? 'Mute Tactile Sound Cues' : 'Enable Tactile Sound Cues', action: () => setSfxEnabled((v) => !v) },
      { id: 'refresh', group: 'Fleet', label: 'Refresh WLED & Camera Fleet (mDNS / UDP / ADB)', action: async () => { await apiPost('/api/controllers/refresh'); await apiPost('/api/cameras/refresh'); await refreshAll() } },
    ]
    for (const e of effects) {
      base.push({
        id: `eff:${e.id}`,
        group: '3D Effects',
        label: `Play Effect: ${e.name}`,
        action: async () => {
          const res = await apiPost('/api/effects/start', { effect_id: e.id, params: e.defaults })
          setEffState(res.state)
          setColorMode('live')
        },
      })
    }
    for (const c of controllers) {
      base.push({
        id: `wled:${c.id}`,
        group: 'Identify WLED',
        label: `Identify Flash: ${c.name} (${c.led_count} LEDs)`,
        hint: c.ip,
        action: () => apiPost(`/api/controllers/${encodeURIComponent(c.id)}/identify`),
      })
    }
    return base
  }, [apiPost, controllers, effState?.running, effects, handleLockAllCams, handlePaintUnmapped, handleStartScan, openQrModal, refreshAll, sfxEnabled, showPip, togglePlay])

  const filteredCmds = useMemo(() => {
    const q = cmdQuery.trim().toLowerCase()
    if (!q) return commands
    return commands.filter((c) => c.label.toLowerCase().includes(q) || c.group.toLowerCase().includes(q))
  }, [cmdQuery, commands])

  const map3d = project?.map_3d ?? null
  const enabledCams = cameras.filter((c) => c.enabled && c.online)
  const selectedCtrls = controllers.filter((c) => c.selected && c.online)
  const totalSelectedLeds = selectedCtrls.reduce((acc, c) => acc + c.led_count, 0)
  const coveragePct = map3d && map3d.total_leds > 0
    ? Math.round(((map3d.measured_count + map3d.interpolated_count) / map3d.total_leds) * 100)
    : 0
  const mappedCountByCtrl = useMemo(() => {
    const counts: Record<string, number> = {}
    if (!map3d) return counts
    for (const l of map3d.leds) {
      if (l.source !== 'unmapped') {
        counts[l.controller_id] = (counts[l.controller_id] || 0) + 1
      }
    }
    return counts
  }, [map3d])
  const offlineControllerIds = useMemo(() => {
    const ids = new Set<string>()
    if (simulationMode) return ids
    const liveById = new Map(controllers.map((c) => [c.id, c]))
    for (const c of controllers) {
      if (!c.online) ids.add(c.id)
    }
    if (project?.controllers) {
      for (const pc of project.controllers) {
        const live = liveById.get(pc.id)
        if (!live || !live.online) {
          ids.add(pc.id)
        }
      }
    }
    return ids
  }, [controllers, project, simulationMode])
  const offlineMappedNames = useMemo(() => {
    if (!project?.controllers) return [] as string[]
    return project.controllers
      .filter((pc) => offlineControllerIds.has(pc.id) && (mappedCountByCtrl[pc.id] || 0) > 0)
      .map((pc) => pc.name)
  }, [project, offlineControllerIds, mappedCountByCtrl])
  const diagList = Object.values(wledDiags)
  const needsTuneCount = diagList.filter((d) => d.reachable && !d.optimized).length
  const optimizedCount = diagList.filter((d) => d.optimized).length
  const pipPausedForFx = autoPausePip && Boolean(effState?.running)

  // Sync local groups from active project when no local edit patch is pending
  useEffect(() => {
    if (Object.keys(groupPatchPendingRef.current).length === 0) {
      setGroups(project?.led_groups || [])
    }
  }, [project?.led_groups])

  const PLANE_ANIM_IDS = useMemo(
    () => new Set(['icy_shooting_stars', 'matrix_rain', 'fire_embers', 'prism_comets', 'laser_pulse', 'aurora_curtain']),
    []
  )
  const editingGroup = useMemo(
    () => (editingGroupId ? groups.find((g) => g.id === editingGroupId) || null : null),
    [editingGroupId, groups]
  )

  const flushGroupPatch = useCallback(async (gid: string) => {
    const patch = groupPatchPendingRef.current[gid]
    if (!patch) return
    delete groupPatchPendingRef.current[gid]
    try {
      await fetch(`/api/groups/${encodeURIComponent(gid)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      })
    } catch {
      // ignore transient drag patch error
    }
  }, [])

  const patchGroupLive = useCallback(
    (gid: string, patch: Partial<LEDGroup> & { clear_shape?: boolean; capture_from_shape?: boolean }, immediate = false) => {
      setGroups((prev) =>
        prev.map((g) => {
          if (g.id !== gid) return g
          return {
            ...g,
            ...patch,
            shape: patch.clear_shape ? null : patch.shape !== undefined ? patch.shape : g.shape,
            corridor: patch.corridor ? { ...g.corridor, ...patch.corridor } : g.corridor,
            params: patch.params ? { ...g.params, ...patch.params } : g.params,
          }
        })
      )
      const prevPending = groupPatchPendingRef.current[gid] || {}
      groupPatchPendingRef.current[gid] = {
        ...prevPending,
        ...patch,
        ...(patch.corridor
          ? { corridor: { ...(prevPending.corridor || {}), ...patch.corridor } as LEDGroup['corridor'] }
          : {}),
        ...(patch.params ? { params: { ...(prevPending.params || {}), ...patch.params } } : {}),
      }
      if (groupPatchTimerRef.current !== null) {
        window.clearTimeout(groupPatchTimerRef.current)
        groupPatchTimerRef.current = null
      }
      if (immediate) {
        void flushGroupPatch(gid)
      } else {
        groupPatchTimerRef.current = window.setTimeout(() => {
          groupPatchTimerRef.current = null
          void flushGroupPatch(gid)
        }, 85)
      }
    },
    [flushGroupPatch]
  )

  const setGroupPhysicalPreview = useCallback(
    async (gid: string, mode: '' | 'paint' | 'planes') => {
      setGroupPreviewMode(mode)
      try {
        const res = await apiPost('/api/effects/start', {
          effect_id: 'group_show',
          params: { preview_group_id: mode ? gid : '', preview_mode: mode },
        })
        setEffState(res.state)
      } catch {
        // ignore
      }
    },
    []
  )

  const closeGroupEditor = useCallback(() => {
    const prevGid = editingGroupId
    setEditingGroupId(null)
    setCaptureMode('orbit')
    if (prevGid) {
      void flushGroupPatch(prevGid)
    }
    if (groupPreviewMode) {
      setGroupPreviewMode('')
      if (effState?.effect_id === 'group_show') {
        queueEffectUpdate({ params: { ...effState.params, preview_group_id: '', preview_mode: '' } })
      }
    }
  }, [editingGroupId, flushGroupPatch, groupPreviewMode, effState, queueEffectUpdate])

  const handleCreateGroup = useCallback(async () => {
    const name = newGroupName.trim()
    if (!name) return
    try {
      const res = await apiPost('/api/groups', { name, animation: 'icy_shooting_stars' })
      setNewGroupName('')
      setGroups(res.groups || [])
      if (res.group?.id) {
        setSelectedGroupId(res.group.id)
        setEditingGroupId(res.group.id)
        setCaptureMode('poly_add')
      }
      const playRes = await apiPost('/api/groups/play', {})
      setEffState(playRes.state)
      notify('celebrate', `Created "${name}" — draw a polygon, brush LEDs in 3D, or tap a Box/Pin chip to add lights!`)
    } catch (e) {
      notify('error', `Could not create group: ${String(e)}`)
    }
  }, [newGroupName, notify])

  const autoFitGroupPlanes = useCallback(
    (grp: LEDGroup, overrideNormal?: [number, number, number], overrideLedIds?: number[]) => {
      if (!map3d) return
      const n = overrideNormal || grp.corridor.normal
      const idList = overrideLedIds ?? grp.led_ids
      const idSet = idList.length > 0 ? new Set(idList) : null
      const dots: number[] = []
      for (const l of map3d.leds) {
        if (l.source === 'unmapped') continue
        if (idSet && !idSet.has(l.global_id)) continue
        dots.push(l.x * n[0] + l.y * n[1] + l.z * n[2])
      }
      if (dots.length < 2) return
      dots.sort((a, b) => a - b)
      const pLo = dots[Math.floor(dots.length * 0.04)]
      const pHi = dots[Math.min(dots.length - 1, Math.floor(dots.length * 0.86))]
      const dStart = Math.round(pLo * 1000) / 1000
      const dEnd = Math.round(Math.max(pLo + 0.06, pHi) * 1000) / 1000
      patchGroupLive(
        grp.id,
        {
          corridor: {
            ...grp.corridor,
            normal: [n[0], n[1], n[2]],
            d_start: dStart,
            d_end: dEnd,
          },
        },
        true
      )
    },
    [map3d, patchGroupLive]
  )

  const handlePaintLeds = useCallback(
    (mode: 'add' | 'erase', hitIds: number[]) => {
      if (!editingGroupId || hitIds.length === 0) return
      setGroups((prev) => {
        const target = prev.find((g) => g.id === editingGroupId)
        if (!target) return prev
        const s = new Set(target.led_ids)
        let changed = false
        for (const id of hitIds) {
          if (mode === 'add') {
            if (!s.has(id)) {
              s.add(id)
              changed = true
            }
          } else {
            if (s.has(id)) {
              s.delete(id)
              changed = true
            }
          }
        }
        if (!changed) return prev
        const nextIds = Array.from(s).sort((a, b) => a - b)
        groupPatchPendingRef.current[editingGroupId] = {
          ...(groupPatchPendingRef.current[editingGroupId] || {}),
          led_ids: nextIds,
        }
        if (groupPatchTimerRef.current !== null) window.clearTimeout(groupPatchTimerRef.current)
        groupPatchTimerRef.current = window.setTimeout(() => {
          groupPatchTimerRef.current = null
          void flushGroupPatch(editingGroupId)
        }, 120)
        return prev.map((g) => (g.id === editingGroupId ? { ...g, led_ids: nextIds } : g))
      })
    },
    [editingGroupId, flushGroupPatch]
  )

  const editingGroupBounds = useMemo(() => {
    if (!editingGroup || !map3d || editingGroup.led_ids.length === 0) return null
    const idSet = new Set(editingGroup.led_ids)
    let minX = Infinity, minY = Infinity, minZ = Infinity
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity
    let count = 0
    for (const l of map3d.leds) {
      if (l.source === 'unmapped' || !idSet.has(l.global_id)) continue
      if (l.x < minX) minX = l.x
      if (l.y < minY) minY = l.y
      if (l.z < minZ) minZ = l.z
      if (l.x > maxX) maxX = l.x
      if (l.y > maxY) maxY = l.y
      if (l.z > maxZ) maxZ = l.z
      count += 1
    }
    if (count === 0) return null
    return {
      center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5] as [number, number, number],
      span: Math.max(0.45, maxX - minX, maxY - minY, maxZ - minZ),
    }
  }, [editingGroup, map3d])

  const editingGroupNormal = useMemo<[number, number, number]>(() => {
    if (!editingGroup) return [0, -1, 0]
    const raw = editingGroup.corridor.normal
    const len = Math.hypot(raw[0], raw[1], raw[2])
    return len > 1e-6 ? [raw[0] / len, raw[1] / len, raw[2] / len] : [0, -1, 0]
  }, [editingGroup])

  const editingGroupPlaneRange = useMemo(() => {
    if (!editingGroup || !map3d) return { min: -2.0, max: 2.0 }
    const idSet = editingGroup.led_ids.length > 0 ? new Set(editingGroup.led_ids) : null
    const n = editingGroupNormal
    let lo = Infinity
    let hi = -Infinity
    for (const l of map3d.leds) {
      if (l.source === 'unmapped') continue
      if (idSet && !idSet.has(l.global_id)) continue
      const d = l.x * n[0] + l.y * n[1] + l.z * n[2]
      if (d < lo) lo = d
      if (d > hi) hi = d
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { min: -2.0, max: 2.0 }
    const pad = Math.max(0.2, (hi - lo) * 0.25)
    return { min: Math.floor((lo - pad) * 100) / 100, max: Math.ceil((hi + pad) * 100) / 100 }
  }, [editingGroup, map3d, editingGroupNormal])

  const captureTool = useMemo<CaptureToolState | null>(() => {
    if (!editingGroup) return null
    return {
      mode: captureMode,
      radiusPx: brushRadiusPx,
      groupLedIds: new Set(editingGroup.led_ids),
      color: editingGroup.color,
    }
  }, [editingGroup, captureMode, brushRadiusPx])

  const isPlaneMode = effState?.effect_id === 'plane_corridor'
  const planeNormal = useMemo<[number, number, number]>(() => {
    const raw = effState?.params?.normal
    if (Array.isArray(raw) && raw.length === 3) {
      const a = Number(raw[0]) || 0
      const b = Number(raw[1]) || 0
      const c = Number(raw[2]) || 0
      const len = Math.hypot(a, b, c)
      if (len > 1e-6) return [a / len, b / len, c / len]
    }
    return [0, -1, 0]
  }, [effState?.params?.normal])
  const planeDStart = Number(effState?.params?.d_start ?? -0.35)
  const planeDEnd = Number(effState?.params?.d_end ?? 0.25)
  const planeClipOutside = effState?.params?.clip_outside !== false
  const planePreview = Boolean(effState?.params?.preview_planes)
  const planeAnimation = String(effState?.params?.animation ?? 'icy_shooting_stars')
  const planeCtrlIds: string[] = Array.isArray(effState?.params?.controller_ids)
    ? (effState?.params?.controller_ids as string[])
    : []

  // Planes are ONLY shown when actively editing a group (in Orbit/Planes mode) or explicitly toggled in legacy plane_corridor!
  const planeEditor = useMemo(() => {
    if (editingGroup) {
      if (captureMode !== 'orbit' || !PLANE_ANIM_IDS.has(editingGroup.animation)) return null
      return {
        visible: true,
        normal: editingGroupNormal,
        d_start: editingGroup.corridor.d_start,
        d_end: editingGroup.corridor.d_end,
        focusCenter: editingGroupBounds?.center,
        focusSpan: editingGroupBounds?.span,
      }
    }
    if (!isPlaneMode || !showPlanes) return null
    return {
      visible: true,
      normal: planeNormal,
      d_start: planeDStart,
      d_end: planeDEnd,
    }
  }, [
    editingGroup,
    captureMode,
    PLANE_ANIM_IDS,
    editingGroupNormal,
    editingGroupBounds,
    isPlaneMode,
    showPlanes,
    planeNormal,
    planeDStart,
    planeDEnd,
  ])

  const handleViewportPlanesChange = useCallback(
    (patch: { d_start?: number; d_end?: number }) => {
      if (editingGroup) {
        patchGroupLive(editingGroup.id, {
          corridor: {
            ...editingGroup.corridor,
            ...(patch.d_start !== undefined ? { d_start: patch.d_start } : {}),
            ...(patch.d_end !== undefined ? { d_end: patch.d_end } : {}),
          },
        })
        return
      }
      setEffState((prev) => {
        if (!prev) return prev
        const params = { ...prev.params, ...patch }
        queueEffectUpdate({ params })
        return { ...prev, params }
      })
    },
    [editingGroup, patchGroupLive, queueEffectUpdate]
  )

  const updatePlaneParams = useCallback(
    (patch: Record<string, unknown>) => {
      setEffState((prev) => {
        if (!prev) return prev
        const params = { ...prev.params, ...patch }
        queueEffectUpdate({ params })
        return { ...prev, params }
      })
    },
    [queueEffectUpdate]
  )

  const autoFitPlanes = useCallback(
    (overrideNormal?: [number, number, number], overrideCtrlIds?: string[]) => {
      if (!map3d) return
      const n = overrideNormal || planeNormal
      const cids = overrideCtrlIds ?? planeCtrlIds
      const cidSet = cids.length > 0 ? new Set(cids) : null
      const dots: number[] = []
      for (const l of map3d.leds) {
        if (l.source === 'unmapped') continue
        if (cidSet && !cidSet.has(l.controller_id)) continue
        dots.push(l.x * n[0] + l.y * n[1] + l.z * n[2])
      }
      if (dots.length < 2) return
      dots.sort((a, b) => a - b)
      const pLo = dots[Math.floor(dots.length * 0.04)]
      const pHi = dots[Math.min(dots.length - 1, Math.floor(dots.length * 0.84))]
      const dStart = Math.round(pLo * 1000) / 1000
      const dEnd = Math.round(Math.max(pLo + 0.08, pHi) * 1000) / 1000
      updatePlaneParams({
        ...(overrideNormal ? { normal: overrideNormal } : {}),
        ...(overrideCtrlIds !== undefined ? { controller_ids: overrideCtrlIds } : {}),
        d_start: dStart,
        d_end: dEnd,
      })
    },
    [map3d, planeNormal, planeCtrlIds, updatePlaneParams]
  )

  const planePitchDeg = Math.round((Math.asin(Math.max(-1, Math.min(1, planeNormal[1]))) * 180) / Math.PI)
  const planeYawDeg = Math.round((Math.atan2(planeNormal[2], planeNormal[0]) * 180) / Math.PI)

  const setPlanePitchYaw = useCallback(
    (pitchDeg: number, yawDeg: number) => {
      const pr = (pitchDeg * Math.PI) / 180
      const yr = (yawDeg * Math.PI) / 180
      const cp = Math.cos(pr)
      const nextN: [number, number, number] = [
        Math.round(cp * Math.cos(yr) * 10000) / 10000,
        Math.round(Math.sin(pr) * 10000) / 10000,
        Math.round(cp * Math.sin(yr) * 10000) / 10000,
      ]
      autoFitPlanes(nextN)
    },
    [autoFitPlanes]
  )

  const handleSavePlanePreset = useCallback(async () => {
    const trimmed = planePresetName.trim()
    if (!trimmed) {
      notify('error', 'Enter a preset name first.')
      return
    }
    setPlaneSaving(true)
    try {
      const extraParams: Record<string, unknown> = {}
      for (const k of ['speed', 'density', 'tail', 'sparkle', 'ambient']) {
        if (effState?.params?.[k] !== undefined) extraParams[k] = effState.params[k]
      }
      await apiPost('/api/plane-presets', {
        name: trimmed,
        corridor: {
          normal: planeNormal,
          d_start: planeDStart,
          d_end: planeDEnd,
          clip_outside: planeClipOutside,
          feather: Number(effState?.params?.feather ?? 0.06),
          controller_ids: planeCtrlIds,
        },
        animation: planeAnimation,
        params: extraParams,
      })
      setPlanePresetName('')
      notify('celebrate', `Saved preset "${trimmed}" to ${project?.name || 'scene'}.`)
      projectRevRef.current = -1
      await refreshAll()
    } catch (e) {
      notify('error', `Failed to save preset: ${String(e)}`)
    } finally {
      setPlaneSaving(false)
    }
  }, [
    planePresetName,
    effState,
    planeNormal,
    planeDStart,
    planeDEnd,
    planeClipOutside,
    planeCtrlIds,
    planeAnimation,
    project?.name,
    notify,
    refreshAll,
  ])

  const planeBoundsRange = useMemo(() => {
    if (!map3d) return { min: -2.0, max: 2.0 }
    let lo = Infinity
    let hi = -Infinity
    for (const l of map3d.leds) {
      if (l.source === 'unmapped') continue
      const d = l.x * planeNormal[0] + l.y * planeNormal[1] + l.z * planeNormal[2]
      if (d < lo) lo = d
      if (d > hi) hi = d
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { min: -2.0, max: 2.0 }
    const pad = Math.max(0.25, (hi - lo) * 0.25)
    return { min: Math.floor((lo - pad) * 100) / 100, max: Math.ceil((hi + pad) * 100) / 100 }
  }, [map3d, planeNormal])

  const handleToggleSimulationMode = useCallback(async () => {
    const next = !simulationMode
    await patchStudioSettings({ simulation_mode: next })
    notify(
      next ? 'celebrate' : 'info',
      next
        ? 'Simulation Mode ON — zero UDP traffic, offline preview active.'
        : 'Simulation Mode OFF — live WLED hardware mode restored.'
    )
    await refreshAll()
  }, [notify, patchStudioSettings, refreshAll, simulationMode])

  const handleExportScene = useCallback(
    (sceneName: string) => {
      const url = `/api/projects/${encodeURIComponent(sceneName)}/export?include_rounds=${exportIncludeRounds ? 'true' : 'false'}`
      window.open(url, '_blank', 'noopener')
      notify('info', `Exporting "${sceneName}.ledscene.zip"...`)
    },
    [exportIncludeRounds, notify]
  )

  const handleImportSceneFile = useCallback(
    async (file: File) => {
      setSceneBusy(true)
      try {
        const r = await fetch(`/api/projects/import?filename=${encodeURIComponent(file.name)}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream' },
          body: await file.arrayBuffer(),
        })
        const data = await r.json().catch(() => ({}))
        if (!r.ok) throw new Error(data.detail || `Import failed (${r.status})`)
        projectRevRef.current = -1
        await refreshAll()
        setScenesOpen(false)
        const simNote = data.simulation_mode ? ' · Simulation Mode enabled' : ''
        notify('celebrate', `Imported scene "${data.active}" (${data.mapped_count}/${data.total_leds} LEDs${simNote}).`)
      } catch (e) {
        notify('error', String(e))
      } finally {
        setSceneBusy(false)
      }
    },
    [notify, refreshAll]
  )

  const handleExportModesPack = useCallback(() => {
    const name = project?.name || 'default'
    window.open(`/api/projects/${encodeURIComponent(name)}/export-modes`, '_blank', 'noopener')
    notify('info', `Exporting "${name}.ledmodes.zip"...`)
  }, [notify, project?.name])

  const handleImportModeFile = useCallback(
    async (file: File) => {
      const lower = file.name.toLowerCase()
      if (lower.endsWith('.py')) {
        const ok = window.confirm(
          `Import Python shader "${file.name}" into scene "${project?.name || 'default'}"?\n\nOnly import .py mode code from people you trust.`
        )
        if (!ok) return
      }
      try {
        const r = await fetch(
          `/api/effects/custom/import?filename=${encodeURIComponent(file.name)}&scope=scene&merge_presets=true&activate=true`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/octet-stream' },
            body: await file.arrayBuffer(),
          }
        )
        const data = await r.json().catch(() => ({}))
        if (!r.ok) throw new Error(data.detail || `Mode import failed (${r.status})`)
        if (Array.isArray(data.effects)) setEffects(data.effects)
        if (data.state) setEffState(data.state)
        if (data.project_modified) {
          projectRevRef.current = -1
          await refreshAll()
        }
        const ids = (data.imported_effect_ids || []) as string[]
        notify(
          'celebrate',
          `Imported ${ids.length} mode${ids.length === 1 ? '' : 's'}${data.merged_groups ? ` · ${data.merged_groups} groups` : ''}${data.merged_presets ? ` · ${data.merged_presets} presets` : ''}.`
        )
      } catch (e) {
        notify('error', String(e))
      }
    },
    [notify, project?.name, refreshAll]
  )

  const handleOpenCodeEditor = useCallback(
    async (effectId: string) => {
      try {
        const r = await fetch(`/api/effects/custom/${encodeURIComponent(effectId)}/source`)
        const data = await r.json()
        if (!r.ok) throw new Error(data.detail || `Failed to load source (${r.status})`)
        setCodeEditor({
          effectId,
          filename: data.filename,
          scope: data.scope,
          path: data.path,
          code: data.code,
          dirty: false,
          saving: false,
          error: data.error || null,
        })
      } catch (e) {
        notify('error', String(e))
      }
    },
    [notify]
  )

  const handleSaveCodeEditor = useCallback(async () => {
    if (!codeEditor || codeEditor.saving) return
    setCodeEditor((prev) => (prev ? { ...prev, saving: true } : null))
    try {
      const r = await fetch(`/api/effects/custom/${encodeURIComponent(codeEditor.effectId)}/source`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: codeEditor.code }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail || `Save failed (${r.status})`)
      if (Array.isArray(data.effects)) setEffects(data.effects)
      if (data.state) setEffState(data.state)
      setCodeEditor((prev) =>
        prev ? { ...prev, dirty: false, saving: false, error: data.error || null } : null
      )
      if (data.error) {
        notify('error', `Saved ${codeEditor.filename} with syntax/load error — see traceback.`)
      } else {
        notify('celebrate', `Saved & hot-reloaded ${codeEditor.filename}.`)
      }
    } catch (e) {
      setCodeEditor((prev) => (prev ? { ...prev, saving: false } : null))
      notify('error', String(e))
    }
  }, [codeEditor, notify])

  const handleCreateNewMode = useCallback(async () => {
    const raw = window.prompt('New custom 3D mode name (e.g. Northern Lights):')?.trim()
    if (!raw) return
    try {
      const res = await apiPost('/api/effects/custom/new', { name: raw, scope: 'scene' })
      if (Array.isArray(res.effects)) setEffects(res.effects)
      if (res.state) setEffState(res.state)
      void patchStudioSettings({ color_mode: 'live' })
      setCodeEditor({
        effectId: res.effect_id,
        filename: res.filename,
        scope: res.scope,
        path: res.path,
        code: res.code,
        dirty: false,
        saving: false,
        error: null,
      })
      notify('celebrate', `Created ${res.filename} — edit here or in your IDE for live hot-reload.`)
    } catch (e) {
      notify('error', String(e))
    }
  }, [apiPost, notify, patchStudioSettings])

  const handleCopyModeCode = useCallback(
    async (effectId: string) => {
      try {
        const r = await fetch(`/api/effects/custom/${encodeURIComponent(effectId)}/source`)
        const data = await r.json()
        if (!r.ok) throw new Error(data.detail || 'Could not load mode source')
        await navigator.clipboard.writeText(data.code || '')
        notify('celebrate', `Copied ${data.filename} to clipboard!`)
      } catch (e) {
        notify('error', String(e))
      }
    },
    [notify]
  )

  const handleSimControl = useCallback(
    async (action: 'pause' | 'resume' | 'step' | 'reset') => {
      try {
        const res = await apiPost('/api/effects/sim-control', { action, step_dt: 1 / 30 })
        if (res.state) setEffState(res.state)
      } catch (e) {
        notify('error', String(e))
      }
    },
    [apiPost, notify]
  )

  const handleRecordClip = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas || recordingClip) return
    if (typeof MediaRecorder === 'undefined' || !('captureStream' in canvas)) {
      notify('error', 'Canvas video recording is not supported in this browser.')
      return
    }
    try {
      const stream = canvas.captureStream(30)
      const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
        ? 'video/webm;codecs=vp9'
        : 'video/webm'
      const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 4_000_000 })
      const chunks: BlobPart[] = []
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data)
      }
      rec.onstop = () => {
        setRecordingClip(false)
        const blob = new Blob(chunks, { type: mime })
        const url = URL.createObjectURL(blob)
        const a = document.createElement('a')
        const effSlug = (effState?.effect_id || 'preview').replace(/[^A-Za-z0-9_-]+/g, '_')
        a.href = url
        a.download = `${project?.name || 'scene'}-${effSlug}.webm`
        a.click()
        setTimeout(() => URL.revokeObjectURL(url), 5000)
        notify('celebrate', `Saved 6s preview clip (${a.download}).`)
      }
      setRecordingClip(true)
      rec.start()
      notify('info', 'Recording 6s 3D preview clip...')
      window.setTimeout(() => {
        if (rec.state !== 'inactive') rec.stop()
      }, 6000)
    } catch (e) {
      setRecordingClip(false)
      notify('error', `Could not record clip: ${String(e)}`)
    }
  }, [effState?.effect_id, notify, project?.name, recordingClip])

  const handleStageDragOver = useCallback((ev: React.DragEvent) => {
    if (Array.from(ev.dataTransfer.types).includes('Files')) {
      ev.preventDefault()
      setDragActive(true)
    }
  }, [])

  const handleStageDragLeave = useCallback((ev: React.DragEvent) => {
    if (ev.currentTarget === ev.target) {
      setDragActive(false)
    }
  }, [])

  const handleStageDrop = useCallback(
    async (ev: React.DragEvent) => {
      ev.preventDefault()
      setDragActive(false)
      const file = ev.dataTransfer.files?.[0]
      if (!file) return
      const lower = file.name.toLowerCase()
      if (lower.endsWith('.ledscene.zip') || lower.endsWith('.json')) {
        await handleImportSceneFile(file)
      } else if (lower.endsWith('.py') || lower.endsWith('.ledmodes.zip')) {
        await handleImportModeFile(file)
      } else if (lower.endsWith('.zip')) {
        await handleImportSceneFile(file)
      } else {
        notify('error', `Unsupported file "${file.name}". Drop a .ledscene.zip, .ledmodes.zip, or .py mode.`)
      }
    },
    [handleImportModeFile, handleImportSceneFile, notify]
  )

  return (
    <div
      className={fieldOpen ? 'stage-root field-open' : 'stage-root'}
      onDragOver={handleStageDragOver}
      onDragLeave={handleStageDragLeave}
      onDrop={(ev) => void handleStageDrop(ev)}
    >
      <input
        ref={sceneFileInputRef}
        type="file"
        accept=".zip,.json"
        style={{ display: 'none' }}
        onChange={(ev) => {
          const f = ev.target.files?.[0]
          ev.target.value = ''
          if (f) void handleImportSceneFile(f)
        }}
      />
      <input
        ref={modeFileInputRef}
        type="file"
        accept=".py,.zip"
        style={{ display: 'none' }}
        onChange={(ev) => {
          const f = ev.target.files?.[0]
          ev.target.value = ''
          if (f) void handleImportModeFile(f)
        }}
      />
      {dragActive && (
        <div className="drop-overlay" onDragLeave={() => setDragActive(false)}>
          <div className="drop-overlay-card">
            <strong>Drop to Load into Studio</strong>
            <span><code>.ledscene.zip</code> loads a full 3D scene · <code>.py</code> or <code>.ledmodes.zip</code> installs &amp; plays a mode</span>
          </div>
        </div>
      )}
      {/* FULL-BLEED 3D STAGE */}
      <div className="stage-canvas">
        <Viewport3D
          acoustic={field.overlay}
          map3d={map3d}
          liveRgbRef={liveRgbRef}
          subscribeLiveRgb={subscribeLiveRgb}
          selectedLedId={selectedLed?.global_id ?? null}
          onSelectLed={handleSelectLed}
          selectedCameraViewId={selectedCamera?.view_id ?? null}
          onSelectCamera={handleSelectCamera}
          showCameras={!fieldOpen && showCameras}
          colorMode={fieldOpen ? 'live' : colorMode}
          offlineControllerIds={offlineControllerIds}
          planeEditor={fieldOpen ? undefined : planeEditor}
          onChangePlanes={handleViewportPlanesChange}
          captureTool={fieldOpen ? undefined : captureTool}
          onPaintLeds={handlePaintLeds}
          nightMode={nightMode}
          ledSize={ledSize}
          onCanvasReady={(c) => {
            canvasRef.current = c
          }}
        />
      </div>

      {/* TOP BENTO TELEMETRY HUD */}
      <header className="hud-top">
        <button
          className="hud-brand"
          onClick={handleBrandClick}
          title="dotfun 3D LED Mapping Studio"
        >
          <span className="brand-logo-wrap">
            <DotfunLogo height={20} />
          </span>
          <span className="brand-divider" />
          <div className="brand-meta">
            <div className="brand-title">
              <span className={`status-orb ${effState?.running ? 'live' : ''}`} />
              <span>LEDMAP 3D</span>
            </div>
            <div className="brand-sub">Spatial Studio</div>
          </div>
          {brandSparkKey > 0 && (
            <span key={brandSparkKey} className="spark-layer" aria-hidden="true">
              {SPARK_VECTORS.map((v, i) => (
                <span
                  key={i}
                  className="spark-dot"
                  style={{ '--sx': v.sx, '--sy': v.sy, background: v.color } as React.CSSProperties}
                />
              ))}
            </span>
          )}
        </button>

        {/* SCENE PICKER (CYCLE + MODAL) */}
        <div className="scene-switcher" title="Switch or manage saved 3D scenes">
          <button
            className="scene-cycle-btn"
            disabled={scenes.length <= 1 || sceneBusy || scanning}
            onClick={() => void handleCycleScene(-1)}
            aria-label="Previous scene"
          >
            ◀
          </button>
          <button
            className="scene-pill"
            onClick={() => setScenesOpen(true)}
          >
            <span className="scene-pill-name">
              {sceneLocked && <span title="Scene locked — scans disabled" aria-label="Locked">🔒</span>}
              <span>{project?.name || 'default'}</span>
              <span style={{ opacity: 0.55, fontSize: 10 }}>▾</span>
            </span>
            <span className="scene-pill-meta">
              {project?.rounds.length ?? 0} round{(project?.rounds.length ?? 0) === 1 ? '' : 's'}
              {sceneLocked ? ' · Locked' : ''}
              {scenes.length > 1 ? ` · ${scenes.length} scenes` : ''}
            </span>
          </button>
          <button
            className="scene-cycle-btn"
            disabled={scenes.length <= 1 || sceneBusy || scanning}
            onClick={() => void handleCycleScene(1)}
            aria-label="Next scene"
          >
            ▶
          </button>
        </div>

        <div className="bento-strip">
          <button
            className="kpi-chip"
            onClick={() => setDrawer(drawer === 'controllers' ? 'closed' : 'controllers')}
            title={
              offlineMappedNames.length > 0
                ? `Offline boxes shown in RED on map: ${offlineMappedNames.join(', ')}`
                : 'WLED Controller Fleet'
            }
          >
            <span className="kpi-label">{simulationMode ? 'SIMULATED FLEET' : 'WLED FLEET'}</span>
            <span className="kpi-val">
              {selectedCtrls.length} <small>({totalSelectedLeds} LEDs)</small>
              {simulationMode ? (
                <small className="sim-kpi-badge"> · SIM</small>
              ) : (
                offlineMappedNames.length > 0 && (
                  <small className="offline-kpi-badge"> · {offlineMappedNames.length} offline</small>
                )
              )}
            </span>
          </button>
          <button className="kpi-chip" onClick={() => setDrawer(drawer === 'cameras' ? 'closed' : 'cameras')}>
            <span className="kpi-label">CAMERA FLEET</span>
            <span className="kpi-val">{enabledCams.length}/{cameras.length} <small>online</small></span>
          </button>
          <button className="kpi-chip" onClick={() => setDrawer(drawer === 'scan' ? 'closed' : 'scan')}>
            <span className="kpi-label">3D COVERAGE</span>
            <span className="kpi-val accent">{coveragePct}% <small>{map3d ? `${map3d.measured_count}/${map3d.total_leds}` : 'unscanned'}</small></span>
            <span className="mini-bar"><span style={{ width: `${coveragePct}%` }} /></span>
            {sparkKey > 0 && (
              <span key={sparkKey} className="spark-layer" aria-hidden="true">
                {SPARK_VECTORS.map((v, i) => (
                  <span
                    key={i}
                    className="spark-dot"
                    style={{ '--sx': v.sx, '--sy': v.sy, background: v.color } as React.CSSProperties}
                  />
                ))}
              </span>
            )}
          </button>
          <div className="kpi-chip static">
            <span className="kpi-label">PRECISION</span>
            <span className="kpi-val">{map3d ? `${map3d.median_reproj_px}px` : '—'} <small>{map3d ? `${map3d.components.length} zone${map3d.components.length === 1 ? '' : 's'}` : ''}</small></span>
          </div>
        </div>

        <div className="hud-right-tools">
          <button
            className={`sim-pill-btn ${simulationMode ? 'active' : ''}`}
            onClick={() => void handleToggleSimulationMode()}
            title={
              simulationMode
                ? 'Simulation Mode ON (zero UDP/WLED traffic) — click to switch to Live Hardware Mode'
                : 'Switch to Offline Simulation Mode (preview & develop modes with zero WLED hardware)'
            }
          >
            <span className="sim-dot" />
            <span>{simulationMode ? 'SIM MODE' : 'LIVE'}</span>
          </button>
          <button
            className={`sfx-btn ${sfxEnabled ? '' : 'muted-sfx'}`}
            onClick={() => setSfxEnabled((v) => !v)}
            title={sfxEnabled ? 'Mute sound cues' : 'Unmute sound cues'}
            aria-label={sfxEnabled ? 'Mute sound cues' : 'Unmute sound cues'}
          >
            {sfxEnabled ? '♪' : '✕'}
          </button>
          <button className="cmd-trigger" onClick={() => { setCmdOpen(true); setCmdQuery(''); setTimeout(() => cmdInputRef.current?.focus(), 20) }}>
            <span>Command</span>
            <kbd>⌘K</kbd>
          </button>
        </div>
        <FieldButton field={field} open={fieldOpen} onClick={() => setDrawer(fieldOpen ? 'effects' : 'field')} />
        <AudioButton enabled={audioEnabled} scope={audioScope} open={() => {
          setDrawer('effects')
          requestAnimationFrame(() => {
            const body = drawerBody.current
            if (body) body.scrollTop = 0
            body?.querySelector<HTMLInputElement>('.audio-reactive input')?.focus({ preventScroll: true })
          })
        }} />
      </header>

      {/* TOAST / SCAN PROGRESS PILL */}
      {(scanning || toast) && (
        <div className={`hud-toast ${toast?.kind === 'error' ? 'error' : toast?.kind === 'celebrate' ? 'celebrate' : ''}`}>
          {scanning ? (
            <div className="scan-progress">
              <div className="scan-progress-row">
                <span>{scanMsg || 'Scanning...'}</span>
                <strong>{scanPct}%</strong>
              </div>
              <div className="progress-track"><div className="progress-fill" style={{ width: `${scanPct}%` }} /></div>
            </div>
          ) : (
            <>
              <span>{toast?.text}</span>
              <button className="icon-btn" onClick={() => setToast(null)} aria-label="Dismiss">✕</button>
            </>
          )}
        </div>
      )}

      {/* COLLAPSIBLE BOTTOM-LEFT LIVE CAMERA PIP STRIP (auto-yields when Cams drawer is open to avoid duplicate MJPEG decoders) */}
      {!fieldOpen && showPip && enabledCams.length > 0 && !pipPausedForFx && drawer !== 'cameras' && (
        <div className="pip-tray">
          <div className="pip-header">
            <span>LIVE CAMERAS ({enabledCams.length})</span>
            <div className="pip-actions">
              <button className="mini-btn" onClick={handleLockAllCams}>Lock AE</button>
              <button className="mini-btn" onClick={() => setShowPip(false)}>Hide</button>
            </div>
          </div>
          <div className="pip-row">
            {enabledCams.map((cam) => (
              <div key={cam.id} className="pip-tile" onClick={() => setDrawer('cameras')}>
                <CameraPreview cameraId={cam.id} alt={cam.name} online={cam.online} paused={scanning} intervalMs={350} />
                <div className="pip-caption">
                  <span>{cam.name}</span>
                  <span className="pip-meta">{cam.transport}{cam.battery >= 0 ? ` · ${cam.battery}%` : ''}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* SELECTED CAMERA SHOT FLOATING INSPECTOR CARD */}
      {!fieldOpen && selectedCamera && (
        <div className="led-inspector">
          <div className="inspector-head">
            <strong>{selectedCamera.camera_name}</strong>
            <button className="icon-btn" onClick={() => setSelectedCamera(null)} aria-label="Close camera inspector">✕</button>
          </div>
          <div className="inspector-meta">
            <span>{selectedCamera.round_id} · Zone {selectedCamera.component_id}</span>
            <span className="tag measured">{selectedCamera.inlier_count} inliers</span>
          </div>
          <div className="mono-coords">
            X {selectedCamera.position[0].toFixed(2)} · Y {selectedCamera.position[1].toFixed(2)} · Z {selectedCamera.position[2].toFixed(2)}
          </div>
          <div className="inspector-foot">
            <span>{selectedCamera.median_reproj_px.toFixed(2)}px median err</span>
            <button
              className="mini-btn danger"
              disabled={deletingCamView || scanning}
              onClick={handleDeleteSelectedCamera}
            >
              {deletingCamView ? 'Re-solving...' : 'Delete Shot'}
            </button>
          </div>
        </div>
      )}

      {/* SELECTED LED FLOATING INSPECTOR CARD */}
      {!fieldOpen && selectedLed && (
        <div className="led-inspector">
          <div className="inspector-head">
            <strong>LED #{selectedLed.global_id}</strong>
            <button className="icon-btn" onClick={() => setSelectedLed(null)} aria-label="Close inspector">✕</button>
          </div>
          <div className="inspector-meta">
            <span>{selectedLed.controller_name} · idx {selectedLed.led_index}</span>
            <span style={{ display: 'flex', gap: 5 }}>
              {offlineControllerIds.has(selectedLed.controller_id) && (
                <span className="tag offline">offline</span>
              )}
              <span className={`tag ${selectedLed.source}`}>{selectedLed.source}</span>
            </span>
          </div>
          <div className="mono-coords">
            X {selectedLed.x.toFixed(3)} · Y {selectedLed.y.toFixed(3)} · Z {selectedLed.z.toFixed(3)}
          </div>
          <div className="inspector-foot">
            <span>{selectedLed.views_count} views · {selectedLed.reproj_error_px}px err</span>
            <button className="mini-btn primary" onClick={() => handleSelectLed(selectedLed)}>Blink LED</button>
          </div>
        </div>
      )}

      {/* RIGHT SLIDE-OVER PRECISION DRAWER */}
      {drawer !== 'closed' && (
        <aside className="hud-drawer">
          <div className="drawer-tabs">
            {(['effects', 'scan', 'cameras', 'controllers'] as const).map((m, idx) => (
              <button key={m} className={drawer === m ? 'active' : ''} onClick={() => setDrawer(m)}>
                <kbd>{idx + 1}</kbd>{' '}
                {m === 'effects' ? '3D FX' : m === 'scan' ? 'Scan' : m === 'cameras' ? 'Cams' : 'WLED'}
              </button>
            ))}
            {fieldOpen && effState?.running && <button className="field-stop" onClick={togglePlay}>Stop</button>}
            <button className="icon-btn" title="Collapse Panel" onClick={() => setDrawer('closed')}>⟩</button>
          </div>

          <div className="drawer-body" key={drawer} ref={drawerBody}>
            {fieldOpen && <FieldPanel field={field} hasMap={Boolean(map3d?.leds.length)}
              simulate={handleToggleSimulationMode} current={effState?.running ? effState.effect_id : undefined}
              play={async id => {
                const res = await apiPost('/api/effects/start', { effect_id: id, params: effects.find(e=>e.id===id)?.defaults })
                setEffState(res.state)
                void patchStudioSettings({ color_mode: 'live' })
                field.setPreview(true)
                field.setMode('inspect')
              }} />}
            {drawer === 'effects' && (
              <>
                <button className="field-entry" onClick={() => setDrawer('field')}>Acoustic Field <span>Sound map ›</span></button>
                <AudioReactive
                  scope={audioScope}
                  settings={audioSettings}
                  apiPost={apiPost}
                  onSettings={applyStudioSettings}
                />
                <div className="card-block groups-studio-card">
                  <div className="groups-head">
                    <div className="section-label" style={{ marginBottom: 0 }}>
                      LED Groups ({groups.filter((g) => g.enabled).length}/{groups.length} on)
                    </div>
                    <button
                      className={`mini-btn ${effState?.effect_id === 'group_show' && effState?.running ? 'primary' : ''}`}
                      disabled={groups.length === 0}
                      onClick={async () => {
                        const res = await apiPost('/api/groups/play', {})
                        setEffState(res.state)
                        setGroupPreviewMode('')
                        void patchStudioSettings({ color_mode: 'live' })
                      }}
                    >
                      {effState?.effect_id === 'group_show' && effState?.running ? 'Playing Groups' : 'Play All'}
                    </button>
                  </div>
                  <div className="plane-preset-save-row" style={{ marginTop: 6 }}>
                    <input
                      type="text"
                      placeholder="New group (Tree, Sidewalk, Bushes, Inside...)"
                      value={newGroupName}
                      onChange={(ev) => setNewGroupName(ev.target.value)}
                      onKeyDown={(ev) => {
                        if (ev.key === 'Enter') void handleCreateGroup()
                      }}
                    />
                    <button className="mini-btn primary" onClick={() => void handleCreateGroup()}>
                      + Add
                    </button>
                  </div>

                  {groups.length === 0 ? (
                    <div className="tiny muted">
                      Create groups for your Tree, Sidewalk, Bushes, or Inside lights—assign LEDs with Polygon Lasso, Paint Brush, or Box/Pin chips, then pick any animation or custom scene per group.
                    </div>
                  ) : (
                    <div className="group-list">
                      {groups.map((grp) => {
                        const isEditing = editingGroupId === grp.id
                        const isSelected = selectedGroupId === grp.id || isEditing
                        const activeGroupEffectMeta = effects.find((ef) => ef.id === grp.animation)
                        const selectableEffects = effects.filter(
                          (ef) => ef.id !== 'group_show' && ef.id !== 'plane_corridor'
                        )
                        return (
                          <div
                            key={grp.id}
                            id={`group-item-${grp.id}`}
                            className={`group-item ${isSelected ? 'selected' : ''} ${isEditing ? 'editing' : ''} ${!grp.enabled ? 'disabled' : ''}`}
                          >
                            <div
                              className="group-row"
                              onClick={() => setSelectedGroupId(grp.id)}
                              style={{ cursor: 'pointer' }}
                            >
                              <label
                                className="group-toggle"
                                title={grp.enabled ? 'Disable group' : 'Enable group'}
                                onClick={(ev) => ev.stopPropagation()}
                              >
                                <input
                                  type="checkbox"
                                  checked={grp.enabled}
                                  onChange={(ev) => patchGroupLive(grp.id, { enabled: ev.target.checked }, true)}
                                />
                                <span className="group-dot" style={{ background: grp.color }} />
                              </label>
                              <div className="group-meta">
                                <strong>{grp.name}</strong>
                                <small>
                                  {grp.led_ids.length} LEDs · {grp.animation.replace(/_/g, ' ')}
                                </small>
                              </div>
                              <button
                                className={`mini-btn ${isEditing ? 'primary' : ''}`}
                                onClick={(ev) => {
                                  ev.stopPropagation()
                                  if (isEditing) {
                                    closeGroupEditor()
                                  } else {
                                    if (editingGroupId) void flushGroupPatch(editingGroupId)
                                    setSelectedGroupId(grp.id)
                                    setEditingGroupId(grp.id)
                                    setCaptureMode('orbit')
                                    setGroupPreviewMode('')
                                    if (effState?.effect_id !== 'group_show') {
                                      void apiPost('/api/groups/play', {}).then((r) => setEffState(r.state))
                                    }
                                  }
                                }}
                              >
                                {isEditing ? 'Done' : 'Edit'}
                              </button>
                              <button
                                className="icon-btn"
                                title="Delete group"
                                onClick={async (ev) => {
                                  ev.stopPropagation()
                                  if (isEditing) closeGroupEditor()
                                  if (selectedGroupId === grp.id) setSelectedGroupId(null)
                                  await fetch(`/api/groups/${encodeURIComponent(grp.id)}`, { method: 'DELETE' })
                                  setGroups((prev) => prev.filter((x) => x.id !== grp.id))
                                  projectRevRef.current = -1
                                  await refreshAll()
                                }}
                              >
                                ✕
                              </button>
                            </div>

                            {isEditing && (
                              <div className="group-editor">
                                <div className="tiny muted" style={{ marginBottom: 4 }}>
                                  1. Select LEDs for {grp.name} ({grp.led_ids.length} selected)
                                </div>
                                <div className="inline-btns">
                                  <button
                                    className={`mini-btn ${captureMode === 'orbit' ? 'primary' : ''}`}
                                    onClick={() => setCaptureMode('orbit')}
                                    title="Orbit camera & drag this group's Ceiling/Floor planes"
                                  >
                                    Orbit &amp; Planes
                                  </button>
                                  <button
                                    className={`mini-btn ${captureMode === 'poly_add' ? 'primary' : ''}`}
                                    onClick={() => setCaptureMode('poly_add')}
                                    title="Click corners around an area in 3D to add LEDs inside polygon"
                                  >
                                    ⬟ + Polygon
                                  </button>
                                  <button
                                    className={`mini-btn ${captureMode === 'poly_erase' ? 'danger' : ''}`}
                                    onClick={() => setCaptureMode('poly_erase')}
                                    title="Draw polygon to remove LEDs from this group"
                                  >
                                    ⬟ − Poly
                                  </button>
                                  <button
                                    className={`mini-btn ${captureMode === 'paint_add' ? 'primary' : ''}`}
                                    onClick={() => setCaptureMode('paint_add')}
                                    title="Left-drag in 3D to paint LEDs into this group"
                                  >
                                    + Brush
                                  </button>
                                  <button
                                    className={`mini-btn ${captureMode === 'paint_erase' ? 'danger' : ''}`}
                                    onClick={() => setCaptureMode('paint_erase')}
                                    title="Left-drag in 3D to erase LEDs from this group"
                                  >
                                    − Brush
                                  </button>
                                </div>

                                {(captureMode === 'paint_add' || captureMode === 'paint_erase') && (
                                  <label className="slider-row" style={{ marginTop: 5 }}>
                                    <span>Brush Size</span>
                                    <strong>{brushRadiusPx}px</strong>
                                    <input
                                      type="range"
                                      min={16}
                                      max={120}
                                      step={4}
                                      value={brushRadiusPx}
                                      onChange={(ev) => setBrushRadiusPx(parseInt(ev.target.value, 10))}
                                    />
                                  </label>
                                )}

                                <div className="inline-btns" style={{ marginTop: 5 }}>
                                  <button
                                    className={`mini-btn ${groupPreviewMode === 'paint' ? 'primary' : ''}`}
                                    onClick={() =>
                                      void setGroupPhysicalPreview(grp.id, groupPreviewMode === 'paint' ? '' : 'paint')
                                    }
                                    title="Light ONLY this group's captured LEDs bright on your real yard"
                                  >
                                    {groupPreviewMode === 'paint' ? 'Lighting Group ✓' : 'Highlight Group on Yard'}
                                  </button>
                                  <button
                                    className="mini-btn"
                                    onClick={() => patchGroupLive(grp.id, { led_ids: [] }, true)}
                                  >
                                    Clear LEDs
                                  </button>
                                </div>

                                {project && project.controllers.length > 0 && map3d && (
                                  <>
                                    <div className="tiny muted" style={{ marginTop: 6, marginBottom: 3 }}>
                                      Quick Add / Remove Boxes &amp; GPIO Strands
                                    </div>
                                    <div className="plane-ctrl-chips">
                                      {project.controllers
                                        .filter((c) => (mappedCountByCtrl[c.id] || 0) > 0)
                                        .flatMap((c) => {
                                          const ctrlLeds = map3d.leds.filter(
                                            (l) => l.controller_id === c.id && l.source !== 'unmapped'
                                          )
                                          const cIds = ctrlLeds.map((l) => l.global_id)
                                          const grpSet = new Set(grp.led_ids)
                                          const inCount = cIds.filter((id) => grpSet.has(id)).length
                                          const allIn = cIds.length > 0 && inCount >= cIds.length * 0.95
                                          const shortName = c.name.split(' ')[0]

                                          const toggleIds = (ids: number[], remove: boolean) => {
                                            const nextSet = new Set(grp.led_ids)
                                            if (remove) ids.forEach((id) => nextSet.delete(id))
                                            else ids.forEach((id) => nextSet.add(id))
                                            const nextIds = Array.from(nextSet).sort((a, b) => a - b)
                                            patchGroupLive(grp.id, { led_ids: nextIds }, true)
                                            if (grp.led_ids.length === 0 && nextIds.length > 1) {
                                              autoFitGroupPlanes(grp, undefined, nextIds)
                                            }
                                          }

                                          const nodes: React.ReactNode[] = [
                                            <button
                                              key={c.id}
                                              className={`mini-btn ${allIn ? 'primary' : ''}`}
                                              title={
                                                allIn
                                                  ? `Remove all of ${c.name} (${cIds.length} LEDs)`
                                                  : `Add all of ${c.name} (${cIds.length} LEDs)`
                                              }
                                              onClick={() => toggleIds(cIds, allIn)}
                                            >
                                              {allIn ? '✓ ' : '+ '}
                                              {shortName}
                                            </button>,
                                          ]

                                          // Also expose per-GPIO-pin chips when a controller has 2+ physical strands
                                          const buses = (c.bus_lengths || []).filter((len) => len > 1)
                                          if (buses.length > 1) {
                                            let offset = 0
                                            buses.forEach((len, pinIdx) => {
                                              const start = offset
                                              const end = offset + len
                                              offset = end
                                              const pinIds = ctrlLeds
                                                .filter((l) => l.led_index >= start && l.led_index < end)
                                                .map((l) => l.global_id)
                                              if (pinIds.length === 0) return
                                              const pinIn = pinIds.filter((id) => grpSet.has(id)).length
                                              const pinAllIn = pinIn >= pinIds.length * 0.95
                                              nodes.push(
                                                <button
                                                  key={`${c.id}-p${pinIdx}`}
                                                  className={`mini-btn pin-chip ${pinAllIn ? 'primary' : ''}`}
                                                  title={`${pinAllIn ? 'Remove' : 'Add'} ${shortName} Pin ${pinIdx + 1} (${pinIds.length} LEDs)`}
                                                  onClick={() => toggleIds(pinIds, pinAllIn)}
                                                >
                                                  {pinAllIn ? '✓ ' : '+ '}
                                                  {shortName}·P{pinIdx + 1}
                                                </button>
                                              )
                                            })
                                          }
                                          return nodes
                                        })}
                                    </div>
                                  </>
                                )}

                                <div className="tiny muted" style={{ marginTop: 8, marginBottom: 4 }}>
                                  2. Scene / Animation for {grp.name}
                                </div>
                                <div className="plane-anim-grid">
                                  {[
                                    { id: 'icy_shooting_stars', label: 'Icy Stars' },
                                    { id: 'matrix_rain', label: 'Matrix Rain' },
                                    { id: 'fire_embers', label: 'Fire Embers' },
                                    { id: 'prism_comets', label: 'Prism Comets' },
                                    { id: 'laser_pulse', label: 'Laser Pulse' },
                                    { id: 'aurora_curtain', label: 'Aurora' },
                                  ].map((a) => (
                                    <button
                                      key={a.id}
                                      className={`mini-btn ${grp.animation === a.id ? 'primary' : ''}`}
                                      onClick={() => {
                                        patchGroupLive(grp.id, { animation: a.id }, true)
                                        if (groupPreviewMode) void setGroupPhysicalPreview(grp.id, '')
                                      }}
                                    >
                                      {a.label}
                                    </button>
                                  ))}
                                </div>

                                <div className="group-select-row" style={{ marginTop: 5 }}>
                                  <select
                                    className="group-select"
                                    value={PLANE_ANIM_IDS.has(grp.animation) ? '' : grp.animation}
                                    onChange={(ev) => {
                                      const val = ev.target.value
                                      if (!val) return
                                      const meta = effects.find((ef) => ef.id === val)
                                      patchGroupLive(
                                        grp.id,
                                        {
                                          animation: val,
                                          params: { ...(meta?.defaults || {}), ...grp.params },
                                        },
                                        true
                                      )
                                      if (groupPreviewMode) void setGroupPhysicalPreview(grp.id, '')
                                    }}
                                  >
                                    <option value="">— Or choose any 3D / Custom Scene Effect —</option>
                                    {selectableEffects.map((ef) => (
                                      <option key={ef.id} value={ef.id}>
                                        {ef.scope && ef.scope !== 'builtin' ? `★ ${ef.name} (Custom)` : ef.name}
                                      </option>
                                    ))}
                                  </select>
                                </div>

                                {(project?.plane_presets?.length ?? 0) > 0 && (
                                  <div className="group-select-row" style={{ marginTop: 4 }}>
                                    <select
                                      className="group-select"
                                      value=""
                                      onChange={(ev) => {
                                        const pid = ev.target.value
                                        const pp = project?.plane_presets?.find((x) => x.id === pid)
                                        if (!pp) return
                                        patchGroupLive(
                                          grp.id,
                                          {
                                            animation: pp.animation,
                                            params: { ...grp.params, ...pp.params },
                                          },
                                          true
                                        )
                                        notify('info', `Applied preset "${pp.name}" to ${grp.name}`)
                                      }}
                                    >
                                      <option value="">— Apply saved Plane Preset to {grp.name} —</option>
                                      {(project?.plane_presets || []).map((pp) => (
                                        <option key={pp.id} value={pp.id}>
                                          {pp.name} ({pp.animation.replace(/_/g, ' ')})
                                        </option>
                                      ))}
                                    </select>
                                  </div>
                                )}

                                <label className="slider-row" style={{ marginTop: 6 }}>
                                  <span>Group Brightness</span>
                                  <strong>{Math.round(grp.brightness * 100)}%</strong>
                                  <input
                                    type="range"
                                    min={0.05}
                                    max={1}
                                    step={0.05}
                                    value={grp.brightness}
                                    onChange={(ev) => patchGroupLive(grp.id, { brightness: parseFloat(ev.target.value) })}
                                  />
                                </label>
                                <label className="slider-row">
                                  <span>Group Speed</span>
                                  <strong>{Number(grp.params.speed ?? 1.0).toFixed(1)}×</strong>
                                  <input
                                    type="range"
                                    min={0.1}
                                    max={3.0}
                                    step={0.1}
                                    value={Number(grp.params.speed ?? 1.0)}
                                    onChange={(ev) =>
                                      patchGroupLive(grp.id, { params: { ...grp.params, speed: parseFloat(ev.target.value) } })
                                    }
                                  />
                                </label>

                                {!PLANE_ANIM_IDS.has(grp.animation) && activeGroupEffectMeta && (
                                  <>
                                    {Object.entries(activeGroupEffectMeta.defaults)
                                      .filter(([k, v]) => k !== 'speed' && (typeof v === 'number' || typeof v === 'boolean'))
                                      .map(([k, defVal]) => {
                                        const label = k.replace(/_/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase())
                                        if (typeof defVal === 'boolean') {
                                          const checked = Boolean(grp.params[k] ?? defVal)
                                          return (
                                            <label key={k} className="check-row" style={{ marginTop: 3 }}>
                                              <input
                                                type="checkbox"
                                                checked={checked}
                                                onChange={(ev) =>
                                                  patchGroupLive(
                                                    grp.id,
                                                    { params: { ...grp.params, [k]: ev.target.checked } },
                                                    true
                                                  )
                                                }
                                              />
                                              <span>{label}</span>
                                            </label>
                                          )
                                        }
                                        const numDef = Number(defVal)
                                        const cur = Number(grp.params[k] ?? numDef)
                                        const maxVal = numDef > 1.5 ? Math.max(5.0, numDef * 2.5) : 1.0
                                        const stepVal = maxVal > 1.5 ? 0.1 : 0.02
                                        return (
                                          <label key={k} className="slider-row">
                                            <span>{label}</span>
                                            <strong>{cur.toFixed(2)}</strong>
                                            <input
                                              type="range"
                                              min={0}
                                              max={maxVal}
                                              step={stepVal}
                                              value={cur}
                                              onChange={(ev) =>
                                                patchGroupLive(grp.id, {
                                                  params: { ...grp.params, [k]: parseFloat(ev.target.value) },
                                                })
                                              }
                                            />
                                          </label>
                                        )
                                      })}
                                  </>
                                )}

                                {PLANE_ANIM_IDS.has(grp.animation) && (
                                  <>
                                    <label className="slider-row">
                                      <span>Density</span>
                                      <strong>{Number(grp.params.density ?? 0.65).toFixed(2)}</strong>
                                      <input
                                        type="range"
                                        min={0.05}
                                        max={1.0}
                                        step={0.02}
                                        value={Number(grp.params.density ?? 0.65)}
                                        onChange={(ev) =>
                                          patchGroupLive(grp.id, {
                                            params: { ...grp.params, density: parseFloat(ev.target.value) },
                                          })
                                        }
                                      />
                                    </label>
                                    <label className="slider-row">
                                      <span>Tail Length</span>
                                      <strong>{Number(grp.params.tail ?? 0.36).toFixed(2)}</strong>
                                      <input
                                        type="range"
                                        min={0.08}
                                        max={0.9}
                                        step={0.02}
                                        value={Number(grp.params.tail ?? 0.36)}
                                        onChange={(ev) =>
                                          patchGroupLive(grp.id, {
                                            params: { ...grp.params, tail: parseFloat(ev.target.value) },
                                          })
                                        }
                                      />
                                    </label>

                                    <div className="tiny muted" style={{ marginTop: 8, marginBottom: 4 }}>
                                      3. Isolated Ceiling / Floor Planes (drag in 3D!)
                                    </div>
                                    <div className="inline-btns">
                                      <button
                                        className={`mini-btn ${groupPreviewMode === 'planes' ? 'primary' : ''}`}
                                        onClick={() =>
                                          void setGroupPhysicalPreview(grp.id, groupPreviewMode === 'planes' ? '' : 'planes')
                                        }
                                      >
                                        {groupPreviewMode === 'planes' ? 'Previewing Planes ✓' : 'Preview Planes on Yard'}
                                      </button>
                                      <button
                                        className={`mini-btn ${grp.corridor.clip_outside ? 'primary' : ''}`}
                                        onClick={() =>
                                          patchGroupLive(
                                            grp.id,
                                            { corridor: { ...grp.corridor, clip_outside: !grp.corridor.clip_outside } },
                                            true
                                          )
                                        }
                                      >
                                        {grp.corridor.clip_outside ? 'Clip: ON' : 'Clip: OFF'}
                                      </button>
                                      <button className="mini-btn" onClick={() => autoFitGroupPlanes(grp)}>
                                        Auto-Fit
                                      </button>
                                    </div>
                                    <div className="inline-btns" style={{ marginTop: 4 }}>
                                      <button className="mini-btn" onClick={() => autoFitGroupPlanes(grp, [0, -1, 0])}>↓ Top→Bot</button>
                                      <button className="mini-btn" onClick={() => autoFitGroupPlanes(grp, [0, 1, 0])}>↑ Bot→Top</button>
                                      <button className="mini-btn" onClick={() => autoFitGroupPlanes(grp, [1, 0, 0])}>→ L→R</button>
                                      <button className="mini-btn" onClick={() => autoFitGroupPlanes(grp, [0, 0, 1])}>↗ F→B</button>
                                      <button
                                        className="mini-btn"
                                        onClick={() => {
                                          const n = editingGroupNormal
                                          patchGroupLive(
                                            grp.id,
                                            {
                                              corridor: {
                                                ...grp.corridor,
                                                normal: [-n[0], -n[1], -n[2]],
                                                d_start: Math.round(-grp.corridor.d_end * 1000) / 1000,
                                                d_end: Math.round(-grp.corridor.d_start * 1000) / 1000,
                                              },
                                            },
                                            true
                                          )
                                        }}
                                      >
                                        ⇄ Flip
                                      </button>
                                    </div>

                                    <label className="slider-row" style={{ marginTop: 5 }}>
                                      <span style={{ color: '#7dd3fc' }}>Plane A (Start)</span>
                                      <strong>{grp.corridor.d_start.toFixed(2)}</strong>
                                      <input
                                        type="range"
                                        min={editingGroupPlaneRange.min}
                                        max={Math.max(editingGroupPlaneRange.min + 0.05, grp.corridor.d_end - 0.04)}
                                        step={0.01}
                                        value={grp.corridor.d_start}
                                        onChange={(ev) =>
                                          patchGroupLive(grp.id, {
                                            corridor: { ...grp.corridor, d_start: parseFloat(ev.target.value) },
                                          })
                                        }
                                      />
                                    </label>
                                    <label className="slider-row">
                                      <span style={{ color: '#fdba74' }}>Plane B (End)</span>
                                      <strong>{grp.corridor.d_end.toFixed(2)}</strong>
                                      <input
                                        type="range"
                                        min={Math.min(editingGroupPlaneRange.max - 0.05, grp.corridor.d_start + 0.04)}
                                        max={editingGroupPlaneRange.max}
                                        step={0.01}
                                        value={grp.corridor.d_end}
                                        onChange={(ev) =>
                                          patchGroupLive(grp.id, {
                                            corridor: { ...grp.corridor, d_end: parseFloat(ev.target.value) },
                                          })
                                        }
                                      />
                                    </label>
                                    {(() => {
                                      const gPitch = Math.round((Math.asin(Math.max(-1, Math.min(1, editingGroupNormal[1]))) * 180) / Math.PI)
                                      const gYaw = Math.round((Math.atan2(editingGroupNormal[2], editingGroupNormal[0]) * 180) / Math.PI)
                                      const setGYawPitch = (pDeg: number, yDeg: number) => {
                                        const pr = (pDeg * Math.PI) / 180
                                        const yr = (yDeg * Math.PI) / 180
                                        const cp = Math.cos(pr)
                                        autoFitGroupPlanes(grp, [
                                          Math.round(cp * Math.cos(yr) * 10000) / 10000,
                                          Math.round(Math.sin(pr) * 10000) / 10000,
                                          Math.round(cp * Math.sin(yr) * 10000) / 10000,
                                        ])
                                      }
                                      return (
                                        <>
                                          <label className="slider-row">
                                            <span>Tilt Pitch</span>
                                            <strong>{gPitch}°</strong>
                                            <input
                                              type="range"
                                              min={-90}
                                              max={90}
                                              step={1}
                                              value={gPitch}
                                              onChange={(ev) => setGYawPitch(parseFloat(ev.target.value), gYaw)}
                                            />
                                          </label>
                                          <label className="slider-row">
                                            <span>Rotate Yaw</span>
                                            <strong>{gYaw}°</strong>
                                            <input
                                              type="range"
                                              min={-180}
                                              max={180}
                                              step={2}
                                              value={gYaw}
                                              onChange={(ev) => setGYawPitch(gPitch, parseFloat(ev.target.value))}
                                            />
                                          </label>
                                        </>
                                      )
                                    })()}
                                  </>
                                )}

                                <button
                                  className="mini-btn primary"
                                  style={{ width: '100%', marginTop: 8 }}
                                  onClick={closeGroupEditor}
                                >
                                  Done Editing {grp.name} (Hide &amp; Lock Planes)
                                </button>
                              </div>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>

                <div className="card-block sim-preview-card">
                  <div className="groups-head">
                    <div className="section-label" style={{ marginBottom: 0 }}>
                      3D Preview &amp; Mode Dev {simulationMode ? '· SIM' : ''}
                    </div>
                    <div className="inline-btns">
                      <button
                        className={`mini-btn ${nightMode ? 'primary' : ''}`}
                        onClick={() => setNightMode((v) => !v)}
                        title="True-dark night background & realistic off-LED floor"
                      >
                        {nightMode ? '🌙 Night' : 'Night'}
                      </button>
                      <button
                        className={`mini-btn ${recordingClip ? 'danger' : ''}`}
                        disabled={recordingClip}
                        onClick={handleRecordClip}
                        title="Record a 6-second .webm video clip of the 3D viewport to share"
                      >
                        {recordingClip ? '● Rec 6s...' : '● Rec 6s'}
                      </button>
                    </div>
                  </div>
                  <div className="sim-control-row">
                    <button
                      className={`mini-btn ${effState?.paused ? 'primary' : ''}`}
                      disabled={!effState?.running}
                      onClick={() => void handleSimControl(effState?.paused ? 'resume' : 'pause')}
                      title="Pause or resume animation clock while keeping live edits visible"
                    >
                      {effState?.paused ? '▶ Resume' : '⏸ Pause'}
                    </button>
                    <button
                      className="mini-btn"
                      disabled={!effState?.running}
                      onClick={() => void handleSimControl('step')}
                      title="Advance one frame (1/30s)"
                    >
                      ⏭ Step
                    </button>
                    <button
                      className="mini-btn"
                      disabled={!effState?.running}
                      onClick={() => void handleSimControl('reset')}
                      title="Reset animation phase clock to t=0"
                    >
                      ↺ t=0
                    </button>
                    <label className="sim-bulb-slider" title="Adjust 3D LED bulb size">
                      <span>Bulb</span>
                      <input
                        type="range"
                        min={0.02}
                        max={0.12}
                        step={0.005}
                        value={ledSize}
                        onChange={(ev) => setLedSize(parseFloat(ev.target.value))}
                      />
                    </label>
                  </div>
                  <div className="inline-btns" style={{ marginTop: 6 }}>
                    <button className="mini-btn primary" onClick={() => void handleCreateNewMode()}>
                      + New Mode
                    </button>
                    <button
                      className="mini-btn"
                      onClick={() => modeFileInputRef.current?.click()}
                      title="Import a .py shader or .ledmodes.zip pack (or drag-and-drop onto canvas)"
                    >
                      Import Mode
                    </button>
                    <button
                      className="mini-btn"
                      onClick={handleExportModesPack}
                      title="Export all scene .py modes, LED groups, and plane presets as .ledmodes.zip"
                    >
                      Export Pack
                    </button>
                  </div>
                </div>

                {effState?.effect_errors && Object.keys(effState.effect_errors).length > 0 && (
                  <div className="card-block effect-error-card">
                    <div className="section-label" style={{ color: '#fca5a5', marginBottom: 4 }}>
                      Custom Mode Errors ({Object.keys(effState.effect_errors).length})
                    </div>
                    {Object.entries(effState.effect_errors).map(([eid, errText]) => (
                      <div key={eid} className="effect-error-item">
                        <div className="groups-head">
                          <strong>{eid}</strong>
                          {(eid.startsWith('scene:') || eid.startsWith('custom:')) && (
                            <button className="mini-btn" onClick={() => void handleOpenCodeEditor(eid)}>
                              Edit Code
                            </button>
                          )}
                        </div>
                        <pre className="effect-traceback">{errText}</pre>
                      </div>
                    ))}
                  </div>
                )}

                <div className="section-label">
                  {simulationMode ? 'Whole-Scene Shaders (3D Simulation · Zero UDP)' : 'Whole-Scene Shaders (UDP DDP :4048)'}
                </div>
                <div className="effect-grid">
                  {effects.map((e) => {
                    const isEditable = e.scope === 'scene' || e.scope === 'custom'
                    return (
                      <div
                        key={e.id}
                        role="button"
                        tabIndex={0}
                        className={`fx-tile ${effState?.effect_id === e.id ? 'selected' : ''}`}
                        onClick={async () => {
                          const res = await apiPost('/api/effects/start', { effect_id: e.id, params: e.defaults })
                          setEffState(res.state)
                          void patchStudioSettings({ color_mode: 'live' })
                        }}
                        onKeyDown={async (ev) => {
                          if (ev.key === 'Enter' || ev.key === ' ') {
                            ev.preventDefault()
                            const res = await apiPost('/api/effects/start', { effect_id: e.id, params: e.defaults })
                            setEffState(res.state)
                            void patchStudioSettings({ color_mode: 'live' })
                          }
                        }}
                      >
                        <span className="fx-tile-head">
                          <strong>{e.name}</strong>
                          {isEditable && (
                            <span className={`fx-scope-badge ${e.scope}`}>
                              {e.scope === 'scene' ? 'Scene' : 'Custom'}
                            </span>
                          )}
                        </span>
                        <small>{e.description}</small>
                        {isEditable && (
                          <div
                            className="fx-tile-actions"
                            onClick={(ev) => ev.stopPropagation()}
                          >
                            <button
                              className="tiny-pill-btn"
                              onClick={() => void handleOpenCodeEditor(e.id)}
                              title="Edit Python source live in Studio (⌘S hot-reload)"
                            >
                              Edit
                            </button>
                            <button
                              className="tiny-pill-btn"
                              onClick={() => void handleCopyModeCode(e.id)}
                              title="Copy Python mode source to clipboard"
                            >
                              Copy
                            </button>
                            <a
                              className="tiny-pill-btn"
                              href={`/api/effects/custom/${encodeURIComponent(e.id)}/source?download=true`}
                              download
                              title="Download .py file"
                            >
                              ↓ .py
                            </a>
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>

                {effState && isPlaneMode && (
                  <div className="card-block plane-studio-card">
                    <div className="section-label">Parallel Planes · Drag Cyan / Coral in 3D</div>
                    <div className="inline-btns">
                      <button
                        className={`mini-btn ${showPlanes ? 'primary' : ''}`}
                        onClick={() => setShowPlanes((v) => !v)}
                      >
                        {showPlanes ? '3D Planes: ON' : '3D Planes: OFF'}
                      </button>
                      <button
                        className={`mini-btn ${planePreview ? 'primary' : ''}`}
                        title="Light Plane A Cyan, Plane B Coral, inside dim white, outside OFF on your real lights"
                        onClick={() => updatePlaneParams({ preview_planes: !planePreview })}
                      >
                        {planePreview ? 'Previewing on Lights' : 'Preview on Lights'}
                      </button>
                      <button
                        className={`mini-btn ${planeClipOutside ? 'primary' : ''}`}
                        onClick={() => updatePlaneParams({ clip_outside: !planeClipOutside })}
                      >
                        {planeClipOutside ? 'Clip: ON' : 'Clip: OFF'}
                      </button>
                    </div>

                    <div className="tiny muted" style={{ marginTop: 6, marginBottom: 4 }}>Animation between planes</div>
                    <div className="plane-anim-grid">
                      {[
                        { id: 'icy_shooting_stars', label: 'Icy Stars' },
                        { id: 'matrix_rain', label: 'Matrix Rain' },
                        { id: 'fire_embers', label: 'Fire Embers' },
                        { id: 'prism_comets', label: 'Prism Comets' },
                        { id: 'laser_pulse', label: 'Laser Pulse' },
                        { id: 'aurora_curtain', label: 'Aurora' },
                      ].map((a) => (
                        <button
                          key={a.id}
                          className={`mini-btn ${planeAnimation === a.id && !planePreview ? 'primary' : ''}`}
                          onClick={() => updatePlaneParams({ animation: a.id, preview_planes: false })}
                        >
                          {a.label}
                        </button>
                      ))}
                    </div>

                    <div className="tiny muted" style={{ marginTop: 8, marginBottom: 4 }}>Orientation &amp; Fit</div>
                    <div className="inline-btns">
                      <button className="mini-btn" onClick={() => autoFitPlanes([0, -1, 0])}>↓ Top→Bot</button>
                      <button className="mini-btn" onClick={() => autoFitPlanes([0, 1, 0])}>↑ Bot→Top</button>
                      <button className="mini-btn" onClick={() => autoFitPlanes([1, 0, 0])}>→ L→R</button>
                      <button className="mini-btn" onClick={() => autoFitPlanes([0, 0, 1])}>↗ Front→Back</button>
                      <button
                        className="mini-btn"
                        onClick={() => {
                          const flipped: [number, number, number] = [-planeNormal[0], -planeNormal[1], -planeNormal[2]]
                          updatePlaneParams({
                            normal: flipped,
                            d_start: Math.round(-planeDEnd * 1000) / 1000,
                            d_end: Math.round(-planeDStart * 1000) / 1000,
                          })
                        }}
                      >
                        ⇄ Flip
                      </button>
                      <button className="mini-btn" onClick={() => autoFitPlanes()}>Auto-Fit</button>
                    </div>

                    <label className="slider-row" style={{ marginTop: 6 }}>
                      <span style={{ color: '#7dd3fc' }}>Plane A (Start)</span>
                      <strong>{planeDStart.toFixed(2)}</strong>
                      <input
                        type="range"
                        min={planeBoundsRange.min}
                        max={Math.max(planeBoundsRange.min + 0.05, planeDEnd - 0.04)}
                        step={0.01}
                        value={planeDStart}
                        onChange={(ev) => updatePlaneParams({ d_start: parseFloat(ev.target.value) })}
                      />
                    </label>
                    <label className="slider-row">
                      <span style={{ color: '#fdba74' }}>Plane B (End)</span>
                      <strong>{planeDEnd.toFixed(2)}</strong>
                      <input
                        type="range"
                        min={Math.min(planeBoundsRange.max - 0.05, planeDStart + 0.04)}
                        max={planeBoundsRange.max}
                        step={0.01}
                        value={planeDEnd}
                        onChange={(ev) => updatePlaneParams({ d_end: parseFloat(ev.target.value) })}
                      />
                    </label>
                    <label className="slider-row">
                      <span>Tilt Pitch</span>
                      <strong>{planePitchDeg}°</strong>
                      <input
                        type="range"
                        min={-90}
                        max={90}
                        step={1}
                        value={planePitchDeg}
                        onChange={(ev) => setPlanePitchYaw(parseFloat(ev.target.value), planeYawDeg)}
                      />
                    </label>
                    <label className="slider-row">
                      <span>Rotate Yaw</span>
                      <strong>{planeYawDeg}°</strong>
                      <input
                        type="range"
                        min={-180}
                        max={180}
                        step={2}
                        value={planeYawDeg}
                        onChange={(ev) => setPlanePitchYaw(planePitchDeg, parseFloat(ev.target.value))}
                      />
                    </label>

                    {project && project.controllers.length > 0 && (
                      <>
                        <div className="tiny muted" style={{ marginTop: 6, marginBottom: 4 }}>Target Boxes</div>
                        <div className="plane-ctrl-chips">
                          <button
                            className={`mini-btn ${planeCtrlIds.length === 0 ? 'primary' : ''}`}
                            onClick={() => autoFitPlanes(undefined, [])}
                          >
                            All
                          </button>
                          {project.controllers
                            .filter((c) => (mappedCountByCtrl[c.id] || 0) > 0)
                            .map((c) => {
                              const on = planeCtrlIds.includes(c.id)
                              return (
                                <button
                                  key={c.id}
                                  className={`mini-btn ${on ? 'primary' : ''}`}
                                  onClick={() => {
                                    const next = on
                                      ? planeCtrlIds.filter((id) => id !== c.id)
                                      : [...planeCtrlIds, c.id]
                                    autoFitPlanes(undefined, next)
                                  }}
                                >
                                  {c.name.split(' ')[0]}
                                </button>
                              )
                            })}
                        </div>
                      </>
                    )}

                    <div className="tiny muted" style={{ marginTop: 8, marginBottom: 4 }}>
                      Saved Scene Presets ({project?.plane_presets?.length ?? 0})
                    </div>
                    <div className="plane-preset-save-row">
                      <input
                        type="text"
                        placeholder="Preset name (e.g. Tree Icy Stars)"
                        value={planePresetName}
                        onChange={(ev) => setPlanePresetName(ev.target.value)}
                        onKeyDown={(ev) => {
                          if (ev.key === 'Enter') void handleSavePlanePreset()
                        }}
                      />
                      <button
                        className="mini-btn primary"
                        disabled={planeSaving}
                        onClick={() => void handleSavePlanePreset()}
                      >
                        {planeSaving ? '...' : 'Save'}
                      </button>
                    </div>
                    {project?.plane_presets && project.plane_presets.length > 0 && (
                      <div className="plane-preset-list">
                        {project.plane_presets.map((pp) => (
                          <div key={pp.id} className="plane-preset-row">
                            <button
                              className="plane-preset-load"
                              onClick={async () => {
                                const res = await apiPost(`/api/plane-presets/${encodeURIComponent(pp.id)}/activate`)
                                setEffState(res.state)
                                setShowPlanes(true)
                                notify('info', `Loaded preset "${pp.name}"`)
                              }}
                            >
                              <strong>{pp.name}</strong>
                              <small>{pp.animation.replace(/_/g, ' ')}</small>
                            </button>
                            <button
                              className="icon-btn"
                              title="Delete preset"
                              onClick={async () => {
                                await fetch(`/api/plane-presets/${encodeURIComponent(pp.id)}`, { method: 'DELETE' })
                                projectRevRef.current = -1
                                await refreshAll()
                              }}
                            >
                              ✕
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {effState && (
                  <div className="card-block">
                    <div className="section-label">Live Parameters</div>
                    <label className="slider-row">
                      <span>Brightness</span>
                      <strong>{Math.round(effState.brightness * 100)}%</strong>
                      <input
                        type="range"
                        min={0.05}
                        max={1}
                        step={0.05}
                        value={effState.brightness}
                        onChange={(ev) => {
                          const b = parseFloat(ev.target.value)
                          setEffState({ ...effState, brightness: b })
                          queueEffectUpdate({ brightness: b })
                        }}
                      />
                    </label>
                    <label className="slider-row">
                      <span>Speed</span>
                      <strong>{Number(effState.params.speed ?? 0.8).toFixed(1)}×</strong>
                      <input
                        type="range"
                        min={0.1}
                        max={3.0}
                        step={0.1}
                        value={Number(effState.params.speed ?? 0.8)}
                        onChange={(ev) => {
                          const speed = parseFloat(ev.target.value)
                          const params = { ...effState.params, speed }
                          setEffState({ ...effState, params })
                          queueEffectUpdate({ params })
                        }}
                      />
                    </label>
                    {(() => {
                      const activeMeta = effects.find((ef) => ef.id === effState.effect_id)
                      if (!activeMeta) return null
                      const skipKeys = new Set(['speed', 'd_start', 'd_end', 'feather', 'clip_outside', 'preview_planes'])
                      return Object.entries(activeMeta.defaults)
                        .filter(([k, v]) => !skipKeys.has(k) && (typeof v === 'number' || typeof v === 'boolean'))
                        .map(([k, defVal]) => {
                          const label = k.replace(/_/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase())
                          if (typeof defVal === 'boolean') {
                            const checked = Boolean(effState.params[k] ?? defVal)
                            return (
                              <label key={k} className="check-row">
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  onChange={(ev) => {
                                    const params = { ...effState.params, [k]: ev.target.checked }
                                    setEffState({ ...effState, params })
                                    queueEffectUpdate({ params })
                                  }}
                                />
                                <span>{k === 'reverse' ? 'Reverse Direction' : label}</span>
                              </label>
                            )
                          }
                          const numDef = Number(defVal)
                          const cur = Number(effState.params[k] ?? numDef)
                          const maxVal = numDef > 1.5 ? Math.max(5.0, numDef * 2.5) : 1.0
                          const stepVal = maxVal > 1.5 ? 0.1 : 0.02
                          return (
                            <label key={k} className="slider-row">
                              <span>{label}</span>
                              <strong>{cur.toFixed(2)}</strong>
                              <input
                                type="range"
                                min={0}
                                max={maxVal}
                                step={stepVal}
                                value={cur}
                                onChange={(ev) => {
                                  const nextVal = parseFloat(ev.target.value)
                                  const params = { ...effState.params, [k]: nextVal }
                                  setEffState({ ...effState, params })
                                  queueEffectUpdate({ params })
                                }}
                              />
                            </label>
                          )
                        })
                    })()}
                    <label className="slider-row">
                      <span>Target FPS</span>
                      <strong>
                        {Math.round(effState.fps)} FPS
                        {effState.sync_fps && effState.effective_fps !== undefined && effState.effective_fps < effState.fps
                          ? ` → ${Math.round(effState.effective_fps)} sync`
                          : ''}
                      </strong>
                      <input
                        type="range"
                        min={15}
                        max={120}
                        step={5}
                        value={Math.round(effState.fps)}
                        onChange={(ev) => {
                          const fps = parseFloat(ev.target.value)
                          setEffState({ ...effState, fps })
                          queueEffectUpdate({ fps })
                        }}
                      />
                    </label>
                    {effState.running && (
                      <div className="perf-strip">
                        <span>Live <strong>{effState.actual_fps ?? 0} FPS</strong></span>
                        <span>Frame <strong>{effState.render_ms ?? 0}ms</strong></span>
                        <span>Jitter <strong>±{effState.jitter_ms ?? 0}ms</strong></span>
                      </div>
                    )}
                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={effState.sync_fps !== false}
                        onChange={async (e) => {
                          const sync_fps = e.target.checked
                          setEffState({ ...effState, sync_fps })
                          const res = await apiPost('/api/effects/update', { sync_fps })
                          if (res?.state) setEffState(res.state)
                        }}
                      />
                      <span>
                        Auto-Sync FPS ({Math.round(effState.recommended_fps ?? 60)} FPS cap
                        {effState.bottleneck_controller ? ` · ${effState.bottleneck_controller}` : ''})
                      </span>
                    </label>
                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={effState.sync_latch !== false}
                        onChange={async (e) => {
                          const sync_latch = e.target.checked
                          setEffState({ ...effState, sync_latch })
                          const res = await apiPost('/api/effects/update', { sync_latch })
                          if (res?.state) setEffState(res.state)
                        }}
                      />
                      <span>
                        Align WS2812B strip latch timing
                        {effState.max_bus_latch_ms ? ` (${effState.max_bus_latch_ms}ms max bus)` : ''}
                      </span>
                    </label>
                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={effState.mode_fade !== false}
                        onChange={async (e) => {
                          const mode_fade = e.target.checked
                          setEffState({ ...effState, mode_fade })
                          const res = await apiPost('/api/effects/update', { mode_fade })
                          if (res?.state) setEffState(res.state)
                        }}
                      />
                      <span>Fade between modes (2 s dissolve)</span>
                    </label>
                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={autoPausePip}
                        onChange={(e) => void patchStudioSettings({ auto_pause_pip: e.target.checked })}
                      />
                      <span>Pause camera PIP during FX (cleaner Wi-Fi)</span>
                    </label>
                    {effState.effect_id === 'sweep_plane' && (
                      <label className="field-col">
                        <span>Sweep Axis</span>
                        <select
                          value={String(effState.params.axis ?? 'y')}
                          onChange={async (ev) => {
                            const params = { ...effState.params, axis: ev.target.value }
                            setEffState({ ...effState, params })
                            await apiPost('/api/effects/update', { params })
                          }}
                        >
                          <option value="x">X Axis (Left–Right)</option>
                          <option value="y">Y Axis (Vertical)</option>
                          <option value="z">Z Axis (Depth)</option>
                          <option value="diag">3D Diagonal</option>
                        </select>
                      </label>
                    )}
                  </div>
                )}

                <div className="card-block">
                  <div className="section-label">3D Viewport & Alignment</div>
                  <div className="seg-group">
                    {(['live', 'coverage', 'controller'] as const).map((m) => (
                      <button key={m} className={colorMode === m ? 'active' : ''} onClick={() => void patchStudioSettings({ color_mode: m })}>
                        {m}
                      </button>
                    ))}
                  </div>
                  {colorMode === 'coverage' && (
                    <div className="coverage-legend">
                      <span><i className="legend-dot measured" />Green: Measured</span>
                      <span><i className="legend-dot interpolated" />Blue: Interpolated</span>
                      <span><i className="legend-dot unmapped" />Red (physical): Unmapped</span>
                    </div>
                  )}
                  <label className="check-row">
                    <input type="checkbox" checked={showCameras} onChange={(e) => void patchStudioSettings({ show_cameras: e.target.checked })} />
                    <span>Show Solved Camera Frustums</span>
                  </label>
                  <label className="slider-row">
                    <span>Metric Scale</span>
                    <strong>{scaleM.toFixed(2)} m</strong>
                    <input type="range" min={0.1} max={5} step={0.1} value={scaleM} onChange={(e) => setScaleM(parseFloat(e.target.value))} />
                  </label>
                  <div className="triple-num">
                    {(['Pitch', 'Yaw', 'Roll'] as const).map((lbl, axis) => (
                      <label key={lbl}>
                        <span>{lbl}°</span>
                        <input
                          type="number"
                          value={rotEuler[axis]}
                          onChange={(e) => {
                            const next: [number, number, number] = [...rotEuler] as [number, number, number]
                            next[axis] = parseFloat(e.target.value) || 0
                            setRotEuler(next)
                          }}
                        />
                      </label>
                    ))}
                  </div>
                  <div className="inline-btns">
                    <button
                      className="mini-btn primary"
                      onClick={async () => {
                        const res = await apiPost('/api/map/auto-level')
                        if (res.rotation_euler_deg) setRotEuler(res.rotation_euler_deg)
                        playLevelSnap(sfxRef.current)
                        notify('info', `Auto-leveled upright (${res.rotation_euler_deg?.join('°, ')}°).`)
                        await refreshAll()
                      }}
                    >
                      Auto-Level Vertical
                    </button>
                    <button
                      className="mini-btn"
                      onClick={async () => {
                        await apiPost('/api/map/solve', {
                          interpolate_occluded: true,
                          scale_meters_per_unit: scaleM,
                          rotation_euler_deg: rotEuler,
                        })
                        playLevelSnap(sfxRef.current)
                        notify('info', 'Updated 3D alignment.')
                        await refreshAll()
                      }}
                    >
                      Apply Alignment
                    </button>
                  </div>
                </div>
              </>
            )}

            {drawer === 'scan' && (
              <>
                <div className="card-block">
                  <div className="section-label">Ternary ECC Optical Scanner</div>
                  <label className="field-col">
                    <span>Targeting Strategy</span>
                    <select value={scanMode} onChange={(e) => void patchStudioSettings({ scan_mode: e.target.value as typeof scanMode })}>
                      <option value="patch_update">Update / Patch Scene (~2s, Auto-detects New &amp; Moved)</option>
                      <option value="ternary_ecc">Full Ternary ECC (New Scene / Full Re-Solve)</option>
                      <option value="delta_ternary">Delta Scan (~15% Anchors + Unmapped/New LEDs)</option>
                      <option value="sequential">Sequential 1-by-1 (Diagnostic)</option>
                    </select>
                  </label>
                  <label className="slider-row">
                    <span>LED Brightness</span>
                    <strong>{brightness}/255</strong>
                    <input type="range" min={40} max={255} value={brightness} onChange={(e) => void patchStudioSettings({ scan_brightness: parseInt(e.target.value, 10) })} />
                  </label>
                  <label className="slider-row">
                    <span>Rolling-Shutter Settle</span>
                    <strong>{settleMs} ms</strong>
                    <input type="range" min={60} max={300} step={10} value={settleMs} onChange={(e) => void patchStudioSettings({ scan_settle_ms: parseInt(e.target.value, 10) })} />
                  </label>
                  <label className="check-row" title="Enable 3 extra strided passes ONLY when scanning milky silicone neon tubes or dense COB strips">
                    <input
                      type="checkbox"
                      checked={diffusedRecovery}
                      onChange={(e) => void patchStudioSettings({ diffused_recovery: e.target.checked })}
                    />
                    <span>Diffused / Neon Tube Recovery (slower, 3 extra passes)</span>
                  </label>
                  {sceneLocked && (
                    <div className="warn-box">
                      <strong>🔒 Scene Locked:</strong> Scanning and round edits are disabled for <b>{project?.name}</b>. Unlock it in the Scene Picker to add or edit rounds.
                    </div>
                  )}
                  <button className="primary full-btn" disabled={!scanning && sceneLocked} onClick={scanning ? handleCancelScan : handleStartScan}>
                    {scanning ? '✕ Cancel Scan' : sceneLocked ? '🔒 Scene Locked' : `Capture Round ${(project?.rounds.length ?? 0) + 1} (${enabledCams.length} Cams)`}
                  </button>
                  <div className="inline-btns">
                    <button
                      className={`mini-btn ${walkAround ? 'primary' : ''}`}
                      disabled={sceneLocked}
                      onClick={() => setWalkAround((v) => !v)}
                    >
                      {walkAround ? `Stop Walk-Around (${walkCountdown}s)` : `Walk-Around Loop (${walkIntervalSec}s)`}
                    </button>
                    {project && project.rounds.length > 0 && (
                      <button
                        className="mini-btn"
                        disabled={sceneLocked || scanning}
                        onClick={async () => {
                          const last = project.rounds[project.rounds.length - 1]
                          const r = await fetch(`/api/rounds/${last.round_id}`, { method: 'DELETE' })
                          if (!r.ok) {
                            const d = await r.json().catch(() => ({}))
                            notify('error', d.detail || `Undo failed (${r.status})`)
                            return
                          }
                          notify('info', `Removed ${last.label} and re-solved the 3D map.`)
                          await refreshAll()
                        }}
                      >
                        Undo Last
                      </button>
                    )}
                  </div>
                  <label className="slider-row">
                    <span>Walk-Around Pause</span>
                    <strong>{walkIntervalSec}s</strong>
                    <input type="range" min={5} max={20} value={walkIntervalSec} onChange={(e) => void patchStudioSettings({ walk_interval_sec: parseInt(e.target.value, 10) })} />
                  </label>
                </div>

                {map3d && map3d.components.length > 1 && (
                  <div className="warn-box">
                    <strong>{map3d.components.length} separate 3D zones:</strong> Capture one bridging round that sees at least 8 LEDs from both zones to stitch them together.
                  </div>
                )}

                <div className="section-label">Captured Rounds ({project?.rounds.length ?? 0})</div>
                <div className="stack-list">
                  {(!project || project.rounds.length === 0) ? (
                    <div className="empty-state">
                      <strong>No rounds captured yet</strong>
                      <span>Point at least two cameras at your lights from different angles, lock exposure, and press <kbd>S</kbd>.</span>
                    </div>
                  ) : (
                    project.rounds.map((r) => (
                      <div key={r.round_id} className="item-card">
                        <div>
                          <strong>{r.label}</strong> <small className="muted">({r.mode} · {r.duration_sec}s)</small>
                          <div className="muted tiny">
                            {r.views.map((v) => `${v.camera_name}: ${v.detection_count ?? Object.keys(v.detections || {}).length}`).join(' · ')}
                          </div>
                        </div>
                        <div className="inline-btns">
                          <button
                            className="mini-btn"
                            disabled={sceneLocked || scanning}
                            onClick={async () => {
                              await apiPost(`/api/rounds/${r.round_id}/toggle`, { enabled: !r.enabled })
                              await apiPost('/api/map/solve', { interpolate_occluded: true })
                              await refreshAll()
                            }}
                          >
                            {r.enabled ? 'On' : 'Off'}
                          </button>
                          <button
                            className="mini-btn"
                            disabled={sceneLocked || scanning}
                            onClick={async () => {
                              const resp = await fetch(`/api/rounds/${r.round_id}`, { method: 'DELETE' })
                              if (!resp.ok) {
                                const d = await resp.json().catch(() => ({}))
                                notify('error', d.detail || `Delete failed (${resp.status})`)
                                return
                              }
                              await refreshAll()
                            }}
                          >
                            ✕
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>
                <a className="btn-link full-btn" href="/api/map/export" download="ledmap_3d.json">
                  Export 3D Map JSON
                </a>
              </>
            )}

            {drawer === 'cameras' && (
              <>
                <div className="inline-btns">
                  <button className="mini-btn" onClick={() => apiPost('/api/cameras/refresh').then(refreshAll)}>Refresh Fleet</button>
                  <button className="mini-btn primary" onClick={handleLockAllCams}>Lock All AE</button>
                  <a className="mini-btn" href="/api/calibration/charuco.png" target="_blank" rel="noreferrer">ChArUco</a>
                  <button className="mini-btn primary" onClick={openQrModal}>Add Phone QR</button>
                </div>
                <div className="inline-add">
                  <input placeholder="http://<phone-or-mac>:8788" value={newCamUrl} onChange={(e) => setNewCamUrl(e.target.value)} />
                  <button
                    className="mini-btn"
                    onClick={async () => {
                      if (!newCamUrl.trim()) return
                      await apiPost('/api/cameras/add', { base_url: newCamUrl })
                      setNewCamUrl('')
                      await refreshAll()
                    }}
                  >
                    Add
                  </button>
                </div>
                <div className="stack-list">
                  {cameras.length === 0 ? (
                    <div className="empty-state">
                      <strong>No cameras on deck yet</strong>
                      <span>Click <b>Add Phone QR</b> to drop an iPhone or Android phone straight into the fleet over Wi-Fi, or paste a remote Mac URL above.</span>
                    </div>
                  ) : (
                    cameras.map((cam) => (
                      <div key={cam.id} className={`cam-drawer-card ${cam.enabled ? '' : 'dim'}`}>
                        <div className="cam-row-top">
                          <div>
                            <strong>{cam.name}</strong>
                            <div className="muted tiny">
                              {cam.platform.toUpperCase()} · {cam.transport} · {cam.width}×{cam.height}
                              {cam.battery >= 0 ? ` · ${cam.battery}%` : ''}
                            </div>
                          </div>
                          <input
                            type="checkbox"
                            checked={cam.enabled}
                            onChange={async (e) => {
                              await apiPost(`/api/cameras/${encodeURIComponent(cam.id)}/enable`, { enabled: e.target.checked })
                              await refreshAll()
                            }}
                          />
                        </div>
                        {cam.config_locked_by_other_app && (
                          <div className="warn-chip">Locked by EMEET STUDIO—capture works; quit that app to lock exposure.</div>
                        )}
                        <CameraPreview
                          className="drawer-preview"
                          cameraId={cam.id}
                          alt={cam.name}
                          online={cam.online}
                          paused={scanning || !cam.enabled}
                          intervalMs={450}
                        />
                        <div className="inline-btns">
                          <button className="mini-btn" onClick={() => apiPost(`/api/cameras/${encodeURIComponent(cam.id)}/config`, { led_preset: true, ae_lock: true, awb_lock: true, af_lock: true })}>LED Lock</button>
                          <button className="mini-btn" onClick={() => apiPost(`/api/cameras/${encodeURIComponent(cam.id)}/config`, { auto_preset: true, ae_lock: false, awb_lock: false, af_lock: false })}>Auto</button>
                          <button
                            className="mini-btn"
                            onClick={async () => {
                              notify('info', `Hold the ChArUco board in front of ${cam.name}...`)
                              const res = await apiPost(`/api/cameras/${encodeURIComponent(cam.id)}/calibrate`, { num_frames: 8, delay_ms: 850 })
                              playLevelSnap(sfxRef.current)
                              notify('celebrate', `Calibrated ${cam.name}—RMS ${res.rms_px}px.`)
                              await refreshAll()
                            }}
                          >
                            Calibrate
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </>
            )}

            {drawer === 'controllers' && (
              <>
                <div className={`wled-watch-pill ${wledWatching && !sceneLocked ? 'live' : 'paused'}`}>
                  <span className="watch-dot" />
                  <span>
                    {wledWatching && !sceneLocked
                      ? 'Listening for new WLEDs · voice alerts active'
                      : 'WLED discovery paused (scene locked)'}
                  </span>
                </div>
                <div className="inline-btns">
                  <button className="mini-btn" onClick={() => apiPost('/api/controllers/refresh').then(refreshAll).then(loadWledDiagnostics)}>Refresh</button>
                  <button
                    className="mini-btn"
                    disabled={scanning || sceneLocked}
                    title="Auto-sync shrunken, grown, or newly checked WLED boxes into this scene"
                    onClick={async () => {
                      const res = await apiPost('/api/controllers/sync-scene')
                      notify('info', res.summary_text || 'Synced WLED lengths with scene.')
                      projectRevRef.current = -1
                      await refreshAll()
                    }}
                  >
                    Sync Lengths
                  </button>
                  <button className="mini-btn" disabled={diagLoading} onClick={loadWledDiagnostics}>
                    {diagLoading ? 'Checking...' : 'Check Speed'}
                  </button>
                  <button className="mini-btn" disabled={scanning || !map3d} onClick={openTrimModal} title="Detect oversized WLED pin lengths from your 3D map and trim ghost LEDs">
                    Trim Pins
                  </button>
                  <button className="mini-btn" onClick={() => apiPost('/api/controllers/select-all', { selected: true }).then(refreshAll)}>Select All</button>
                  <button className="mini-btn" onClick={() => apiPost('/api/controllers/select-all', { selected: false }).then(refreshAll)}>Clear</button>
                </div>
                <div className="wled-opt-bar">
                  <div className="tiny">
                    <strong>{optimizedCount}</strong> optimized ·{' '}
                    <strong className={needsTuneCount > 0 ? 'warn-text' : ''}>{needsTuneCount}</strong> need tuning
                  </div>
                  <button
                    className={`mini-btn ${needsTuneCount > 0 ? 'primary' : ''}`}
                    disabled={optimizingId !== null || needsTuneCount === 0}
                    onClick={handleOptimizeAll}
                  >
                    {optimizingId === '__all__'
                      ? 'Optimizing...'
                      : needsTuneCount > 0
                        ? `Optimize All (${needsTuneCount})`
                        : 'All Optimized'}
                  </button>
                </div>
                <div className="inline-add">
                  <input placeholder="Add WLED IP (e.g. 192.168.1.50)" value={newWledIp} onChange={(e) => setNewWledIp(e.target.value)} />
                  <button
                    className="mini-btn"
                    onClick={async () => {
                      if (!newWledIp.trim()) return
                      await apiPost('/api/controllers/add', { ip: newWledIp })
                      setNewWledIp('')
                      await refreshAll()
                      await loadWledDiagnostics()
                    }}
                  >
                    Add
                  </button>
                </div>
                <div className="stack-list">
                  {controllers.length === 0 ? (
                    <div className="empty-state">
                      <strong>No WLED controllers found yet</strong>
                      <span>Make sure your ESP32s are on the same network, or paste a controller IP above to add it manually.</span>
                    </div>
                  ) : (
                    controllers.map((c) => {
                      const diag = wledDiags[c.id]
                      const mappedCnt = mappedCountByCtrl[c.id] || 0
                      const inScene = Boolean(project?.controllers.some((pc) => pc.id === c.id))
                      return (
                        <div key={c.id} className={c.online ? 'wled-card' : 'wled-card offline'}>
                          <div className="wled-card-top">
                            <label className="check-row">
                              <input
                                type="checkbox"
                                checked={c.selected}
                                onChange={async (e) => {
                                  await apiPost(`/api/controllers/${encodeURIComponent(c.id)}/select`, { selected: e.target.checked })
                                  await refreshAll()
                                }}
                              />
                              <div>
                                <strong>{c.name}</strong>
                                <div className="muted tiny">{c.ip} · {c.led_count} LEDs · v{c.version}</div>
                              </div>
                            </label>
                            <div className="inline-btns">
                              {c.bridge_only && (
                                <span className="tag bridge">Temp Bridge</span>
                              )}
                              {diag ? (
                                diag.optimized ? (
                                  <span className="tag measured">Optimized</span>
                                ) : diag.reachable ? (
                                  <span className="tag warn">Needs Tune</span>
                                ) : (
                                  <span className="tag offline">Offline</span>
                                )
                              ) : null}
                            </div>
                          </div>
                          <label className="bridge-check">
                            <input
                              type="checkbox"
                              checked={Boolean(c.bridge_only)}
                              onChange={async (e) => {
                                const next = e.target.checked
                                await apiPost(`/api/controllers/${encodeURIComponent(c.id)}/bridge`, { bridge_only: next })
                                notify(
                                  'info',
                                  next
                                    ? `${c.name} marked as Temporary Bridge (per-round tie-point only; movable between scans).`
                                    : `${c.name} restored to permanent 3D map.`
                                )
                                await refreshAll()
                              }}
                            />
                            <span>
                              Temporary bridge <small className="muted">(movable per scan · excluded from fused map &amp; FX)</small>
                            </span>
                          </label>
                          {diag?.reachable && (
                            <div className="wled-diag-meta">
                              <span>{diag.live_fps ?? 0} FPS live</span>
                              <span>~{diag.hw_max_fps} FPS max</span>
                              <span>{diag.rssi} dBm</span>
                              {diag.fps_cap ? <span>cap {diag.fps_cap}</span> : <span>uncapped</span>}
                            </div>
                          )}
                          {diag && !diag.optimized && diag.issues.length > 0 && (
                            <div className="diag-issues">{diag.issues.join(' · ')}</div>
                          )}
                          <div className="inline-btns">
                            <button className="mini-btn" onClick={() => apiPost(`/api/controllers/${encodeURIComponent(c.id)}/identify`)}>
                              Blink
                            </button>
                            {diag?.reachable && !diag.optimized && (
                              <button
                                className="mini-btn primary"
                                disabled={optimizingId !== null}
                                onClick={() => handleOptimizeOne(c)}
                              >
                                {optimizingId === c.id ? 'Tuning...' : 'Optimize'}
                              </button>
                            )}
                            {mappedCnt >= 2 && !c.bridge_only && (
                              <button
                                className="mini-btn"
                                disabled={uploading2dId !== null}
                                title="Uploads a non-locking 2D ledmap.json to this ESP32 for native onboard WLED 2D effects when Studio isn't streaming."
                                onClick={() => handleUpload2dMap(c)}
                              >
                                {uploading2dId === c.id ? 'Pushing...' : 'Push 2D Map'}
                              </button>
                            )}
                            {project?.controllers.some((pc) => pc.id === c.id) && (
                              <>
                                <button
                                  className="mini-btn"
                                  disabled={scanning || sceneLocked}
                                  title="Clear old positions for this box only so Paint Unmapped lights it RED for re-scanning"
                                  onClick={async () => {
                                    if (!window.confirm(`Mark "${c.name}" for re-mapping? Old positions for this box will be cleared (other boxes stay untouched).`)) return
                                    const res = await apiPost('/api/map/reset-controller', { controller_id: c.id })
                                    void patchStudioSettings({ scan_mode: 'patch_update' })
                                    projectRevRef.current = -1
                                    notify('info', res.summary_text || `Marked ${c.name} for re-mapping.`)
                                    await refreshAll()
                                  }}
                                >
                                  Re-map
                                </button>
                                <button
                                  className="mini-btn danger"
                                  disabled={scanning || sceneLocked}
                                  title="Remove this retired/taken-down box from the active scene (0 scans, auto-backup)"
                                  onClick={async () => {
                                    if (!window.confirm(`Remove "${c.name}" from scene "${project?.name}"? (A backup of project.json is saved first.)`)) return
                                    const r = await fetch(`/api/projects/controllers/${encodeURIComponent(c.id)}`, { method: 'DELETE' })
                                    const d = await r.json().catch(() => ({}))
                                    if (!r.ok) {
                                      notify('error', d.detail || `Remove failed (${r.status})`)
                                      return
                                    }
                                    projectRevRef.current = -1
                                    notify('info', d.summary_text || `Removed ${c.name} from scene.`)
                                    await refreshAll()
                                  }}
                                >
                                  Remove
                                </button>
                              </>
                            )}
                            <button
                              className="mini-btn danger keep-solid"
                              disabled={scanning || (inScene && sceneLocked)}
                              title="Delete this controller from Studio, online or not. Discovery will not add it again until you add it by IP."
                              onClick={() => deleteController(c.id, c.name, inScene)}
                            >
                              Delete
                            </button>
                          </div>
                        </div>
                      )
                    })
                  )}
                  {project && project.controllers.filter((pc) => !controllers.some((lc) => lc.id === pc.id)).length > 0 && (
                    <>
                      <div className="section-label" style={{ marginTop: 10 }}>Offline / Taken-Down Scene Boxes</div>
                      {project.controllers
                        .filter((pc) => !controllers.some((lc) => lc.id === pc.id))
                        .map((pc) => (
                          <div key={pc.id} className="wled-card offline">
                            <div className="wled-card-top">
                              <div>
                                <strong>{pc.name}</strong>
                                <div className="muted tiny">{pc.ip} · {pc.led_count} LEDs · offline</div>
                              </div>
                              <button
                                className="mini-btn danger keep-solid"
                                disabled={scanning || sceneLocked}
                                onClick={() => deleteController(pc.id, pc.name, true)}
                              >
                                Delete
                              </button>
                            </div>
                          </div>
                        ))}
                    </>
                  )}
                </div>
              </>
            )}
          </div>

          <div className="drawer-footer-note">
            <span>Run Good · Look Good · Feel Good</span>
            <a href="https://www.dotfun.co" target="_blank" rel="noreferrer">dotfun.co</a>
          </div>
        </aside>
      )}

      {/* BOTTOM FLOATING FIELD DOCK */}
      <div className="floating-dock">
        <button className={`dock-btn ${effState?.running ? 'live' : ''}`} onClick={togglePlay} title="Space">
          <span>
            {effState?.running
              ? simulationMode
                ? '■ Stop Sim'
                : '■ Stop DDP'
              : simulationMode
                ? '▶ Play Sim'
                : '▶ Play DDP'}
          </span>
          <kbd>Space</kbd>
        </button>
        <button
          className="dock-btn primary"
          disabled={!scanning && (sceneLocked || simulationMode)}
          onClick={scanning ? handleCancelScan : handleStartScan}
          title={
            simulationMode
              ? 'Disabled in Simulation Mode'
              : sceneLocked
                ? 'Scene is locked — unlock in Scene Picker to scan'
                : 'S'
          }
        >
          <span>{scanning ? '✕ Cancel Scan' : simulationMode ? 'Sim Mode' : sceneLocked ? '🔒 Locked' : 'Scan Round'}</span>
          <kbd>S</kbd>
        </button>
        <button
          className={`dock-btn ${paintHolding ? 'live' : ''}`}
          disabled={simulationMode}
          onClick={handlePaintUnmapped}
          title={simulationMode ? 'Disabled in Simulation Mode' : 'P'}
        >
          <span>Paint Unmapped</span>
          <kbd>P</kbd>
        </button>
        <button
          className="dock-btn"
          disabled={simulationMode}
          onClick={handleLockAllCams}
          title={simulationMode ? 'Disabled in Simulation Mode' : 'L'}
        >
          <span>Lock Cams</span>
          <kbd>L</kbd>
        </button>
        <button className={`dock-btn ${showCameras ? 'active' : ''}`} onClick={handleToggleShowCameras} title="Toggle solved camera frustums in 3D viewer (C)">
          <span>{showCameras ? '3D Cams' : '3D Cams Off'}</span>
          <kbd>C</kbd>
        </button>
        <button className={`dock-btn ${showPip ? 'active' : ''}`} onClick={() => void patchStudioSettings({ show_pip: !showPip })}>
          <span>PIP ({enabledCams.length})</span>
        </button>
        <button className="dock-btn" onClick={openQrModal}>
          <span>Add Phone</span>
        </button>
        <button className={`dock-btn ${drawer !== 'closed' ? 'active' : ''}`} onClick={() => setDrawer(drawer === 'closed' ? 'effects' : 'closed')}>
          <span>Inspector</span>
        </button>
      </div>

      {/* SCENE PICKER / MANAGER MODAL */}
      {scenesOpen && (
        <div className="cmd-backdrop" onClick={() => setScenesOpen(false)}>
          <div className="scene-modal" onClick={(e) => e.stopPropagation()}>
            <div className="qr-head">
              <div>
                <strong>Scenes ({scenes.length})</strong>
                <div className="muted tiny">Switch between saved 3D installations or start a fresh scene for a new venue. Syncs live across all open browsers.</div>
              </div>
              <button className="icon-btn" onClick={() => setScenesOpen(false)} aria-label="Close">✕</button>
            </div>
            <div className="inline-add">
              <input
                placeholder="New scene name (e.g. festival-tent-2026)"
                value={newSceneName}
                onChange={(e) => setNewSceneName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void handleCreateScene()
                }}
              />
              <button
                className="mini-btn primary"
                disabled={!newSceneName.trim() || sceneBusy || scanning}
                onClick={() => void handleCreateScene()}
              >
                + New Scene
              </button>
              <button
                className="mini-btn"
                disabled={sceneBusy || scanning}
                onClick={() => sceneFileInputRef.current?.click()}
                title="Import a shared .ledscene.zip or project.json (or drag-and-drop onto canvas)"
              >
                Import Scene
              </button>
            </div>
            <label className="tiny muted" style={{ display: 'flex', alignItems: 'center', gap: 6, margin: '6px 0 8px' }}>
              <input
                type="checkbox"
                checked={exportIncludeRounds}
                onChange={(ev) => setExportIncludeRounds(ev.target.checked)}
              />
              Include raw 2D scan rounds when exporting (larger backup file; unchecked = compact ~300 KB sim bundle + MODE_GUIDE.md)
            </label>
            <div className="scene-list">
              {scenes.map((sc) => {
                const isActive = sc.name === project?.name
                const mappedTot = sc.measured_count + (sc.interpolated_count || 0)
                return (
                  <div key={sc.name} className={`scene-row ${isActive ? 'active' : ''}`}>
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <strong>{sc.name}</strong>
                        {isActive && <span className="tag measured">Active</span>}
                        {sc.locked && <span className="tag locked">🔒 Locked</span>}
                      </div>
                      <div className="muted tiny">
                        {sc.rounds} round{sc.rounds === 1 ? '' : 's'} · {mappedTot}/{sc.total_leds} LEDs
                        {sc.median_reproj_px ? ` · ${sc.median_reproj_px}px err` : ''}
                      </div>
                    </div>
                    <div className="inline-btns">
                      {!isActive && (
                        <button
                          className="mini-btn primary"
                          disabled={sceneBusy || scanning}
                          onClick={() => {
                            void handleLoadScene(sc.name)
                            setScenesOpen(false)
                          }}
                        >
                          Load
                        </button>
                      )}
                      <button
                        className="mini-btn"
                        disabled={sceneBusy || scanning}
                        title={sc.locked ? 'Unlock scene to allow scans' : 'Lock scene to prevent accidental scans'}
                        onClick={() => void handleToggleLockScene(sc.name, !sc.locked)}
                      >
                        {sc.locked ? '🔓 Unlock' : '🔒 Lock'}
                      </button>
                      <button
                        className="mini-btn"
                        disabled={sceneBusy || scanning}
                        title="Export shareable .ledscene.zip bundle for offline Simulation Mode"
                        onClick={() => handleExportScene(sc.name)}
                      >
                        Export
                      </button>
                      <button
                        className="mini-btn"
                        disabled={sceneBusy || scanning}
                        title="Create an unlocked backup copy of this scene"
                        onClick={() => void handleDuplicateScene(sc.name)}
                      >
                        Duplicate
                      </button>
                      <button
                        className="mini-btn"
                        disabled={sceneBusy || scanning}
                        onClick={() => void handleRenameScene(sc.name)}
                      >
                        Rename
                      </button>
                      {scenes.length > 1 && (
                        <button
                          className="mini-btn danger"
                          disabled={sceneBusy || scanning || Boolean(sc.locked)}
                          title={sc.locked ? 'Unlock scene before deleting' : 'Delete scene permanently'}
                          onClick={() => void handleDeleteScene(sc.name)}
                        >
                          Delete
                        </button>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      )}

      {/* WLED PIN-TRIM PREVIEW MODAL */}
      {trimOpen && (
        <div className="cmd-backdrop" onClick={() => setTrimOpen(false)}>
          <div className="scene-modal" onClick={(e) => e.stopPropagation()}>
            <div className="qr-head">
              <div>
                <strong>Trim Ghost LEDs on WLED Pins</strong>
                <div className="muted tiny">Backs up <code>project.json</code>, resizes oversized WLED pins to exact physical length, and remaps all rounds losslessly.</div>
              </div>
              <button className="icon-btn" onClick={() => setTrimOpen(false)} aria-label="Close">✕</button>
            </div>
            {trimLoading ? (
              <div className="muted">Analyzing live WLED pin configs against 3D map...</div>
            ) : !trimPreview || Object.keys(trimEdits).length === 0 ? (
              <div className="empty-state">
                <strong>All WLED pins already look tight!</strong>
                <span>No oversized ghost LED tails were detected on your active controllers.</span>
              </div>
            ) : (
              <>
                <div className="muted tiny">
                  Detected <strong>{trimPreview.total_ghost_leds}</strong> ghost LEDs · UDP packets/frame: <strong>{trimPreview.current_total_pkts} → {trimPreview.suggested_total_pkts}</strong>
                </div>
                <div className="scene-list">
                  {trimPreview.controllers
                    .filter((c) => c.reachable && c.can_trim && c.buses)
                    .map((c) => {
                      const vals = trimEdits[c.controller_id] || c.buses!.map((b) => b.suggested_len)
                      return (
                        <div key={c.controller_id} className="wled-card">
                          <div className="wled-card-top">
                            <div>
                              <strong>{c.name}</strong>
                              <div className="muted tiny">{c.ip} · {c.current_total} → {vals.reduce((a, b) => a + b, 0)} LEDs · wire max {c.current_hw_max_fps} → {c.suggested_hw_max_fps} FPS</div>
                            </div>
                          </div>
                          {c.buses!.map((b, bi) => (
                            <div key={b.bus_index} className="trim-bus-row">
                              <span>
                                Bus {b.bus_index} (GPIO {Array.isArray(b.pin) ? b.pin.join(',') : b.pin}) · cur {b.current_len}, last mapped #{b.last_dense_rel}
                              </span>
                              <input
                                type="number"
                                min={1}
                                max={b.current_len}
                                value={vals[bi] ?? b.suggested_len}
                                onChange={(e) => {
                                  const v = Math.max(1, Math.min(b.current_len, parseInt(e.target.value, 10) || 1))
                                  setTrimEdits((prev) => {
                                    const arr = [...(prev[c.controller_id] || vals)]
                                    arr[bi] = v
                                    return { ...prev, [c.controller_id]: arr }
                                  })
                                }}
                              />
                            </div>
                          ))}
                        </div>
                      )
                    })}
                </div>
                <div className="inline-btns" style={{ justifyContent: 'flex-end' }}>
                  <button className="mini-btn" onClick={() => setTrimOpen(false)}>Cancel</button>
                  <button
                    className="mini-btn primary"
                    disabled={trimApplying}
                    onClick={() => void handleApplyPinTrim()}
                  >
                    {trimApplying ? 'Trimming & Remapping...' : 'Apply & Remap Scene'}
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* PHONE APK INSTALL QR MODAL */}
      {qrOpen && (
        <div className="cmd-backdrop" onClick={() => setQrOpen(false)}>
          <div className="qr-modal" onClick={(e) => e.stopPropagation()}>
            <div className="qr-head">
              <div>
                <div style={{ marginBottom: 6 }}><DotfunLogo height={18} /></div>
                <strong>Add a Phone to the Fleet (iPhone &amp; Android)</strong>
                <div className="muted tiny">iPhones: scan the <b>Instant Web Cam (HTTPS)</b> QR code to stream straight from Safari (zero install—tap <i>Show Details → visit this website</i> once). Android: scan either QR to install the APK or use Web Cam.</div>
              </div>
              <button className="icon-btn" onClick={() => setQrOpen(false)} aria-label="Close">✕</button>
            </div>
            <div className="qr-grid">
              {installUrls.length === 0 ? (
                <div className="qr-card" style={{ gridColumn: '1 / -1' }}>
                  <div className="muted">{qrLoading ? 'Loading QR codes...' : 'Studio host did not respond yet.'}</div>
                  <button className="mini-btn primary" onClick={loadInstallUrls}>Retry</button>
                </div>
              ) : (
                installUrls.map((item) => {
                  const isCam = item.url.endsWith('/cam')
                  return (
                    <div key={item.url} className={`qr-card ${isCam ? 'featured' : ''}`}>
                      <div className="section-label">{item.label}</div>
                      <img
                        className="qr-img"
                        src={`/api/install-qr.png?url=${encodeURIComponent(item.url)}`}
                        alt={item.label}
                      />
                      <a className="qr-url" href={item.url} target="_blank" rel="noreferrer">{item.url}</a>
                    </div>
                  )
                })
              )}
            </div>
          </div>
        </div>
      )}

      {/* IN-BROWSER PYTHON MODE CODE EDITOR MODAL */}
      {codeEditor && (
        <div
          className="cmd-backdrop"
          onClick={() => {
            if (!codeEditor.dirty || window.confirm('Discard unsaved changes?')) {
              setCodeEditor(null)
            }
          }}
        >
          <div className="code-editor-modal" onClick={(e) => e.stopPropagation()}>
            <div className="qr-head">
              <div>
                <strong>
                  {codeEditor.filename} {codeEditor.dirty ? '●' : ''}
                </strong>
                <div className="muted tiny" style={{ fontFamily: 'monospace', wordBreak: 'break-all' }}>
                  {codeEditor.path} (edits sync 1:1 with disk &amp; hot-reload live)
                </div>
              </div>
              <div className="inline-btns">
                <button
                  className="mini-btn primary"
                  disabled={codeEditor.saving}
                  onClick={() => void handleSaveCodeEditor()}
                >
                  {codeEditor.saving ? 'Saving...' : 'Save & Reload (⌘S)'}
                </button>
                <button
                  className="mini-btn"
                  onClick={() => void handleCopyModeCode(codeEditor.effectId)}
                >
                  Copy
                </button>
                <a
                  className="mini-btn"
                  href={`/api/effects/custom/${encodeURIComponent(codeEditor.effectId)}/source?download=true`}
                  download
                >
                  ↓ .py
                </a>
                <button
                  className="icon-btn"
                  onClick={() => {
                    if (!codeEditor.dirty || window.confirm('Discard unsaved changes?')) {
                      setCodeEditor(null)
                    }
                  }}
                  aria-label="Close code editor"
                >
                  ✕
                </button>
              </div>
            </div>
            <textarea
              className="code-editor-textarea"
              spellCheck={false}
              value={codeEditor.code}
              onChange={(ev) =>
                setCodeEditor((prev) =>
                  prev ? { ...prev, code: ev.target.value, dirty: true } : null
                )
              }
              onKeyDown={(ev) => {
                if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === 's') {
                  ev.preventDefault()
                  void handleSaveCodeEditor()
                } else if (ev.key === 'Tab') {
                  ev.preventDefault()
                  const el = ev.currentTarget
                  const start = el.selectionStart
                  const end = el.selectionEnd
                  const next = codeEditor.code.slice(0, start) + '    ' + codeEditor.code.slice(end)
                  setCodeEditor((prev) => (prev ? { ...prev, code: next, dirty: true } : null))
                  requestAnimationFrame(() => {
                    el.selectionStart = el.selectionEnd = start + 4
                  })
                }
              }}
            />
            {codeEditor.error || effState?.effect_errors?.[codeEditor.effectId] ? (
              <pre className="effect-traceback" style={{ marginTop: 8 }}>
                {codeEditor.error || effState?.effect_errors?.[codeEditor.effectId]}
              </pre>
            ) : (
              <div className="tiny" style={{ color: '#34d399', marginTop: 6 }}>
                ✓ Loaded cleanly — press ⌘S / Ctrl+S anytime to save and hot-reload in 3D.
              </div>
            )}
          </div>
        </div>
      )}

      {/* ⌘K COMMAND PALETTE */}
      {cmdOpen && (
        <div className="cmd-backdrop" onClick={() => setCmdOpen(false)}>
          <div className="cmd-modal" onClick={(e) => e.stopPropagation()}>
            <input
              ref={cmdInputRef}
              className="cmd-input"
              placeholder="Jump to a field action, 3D shader, or WLED controller..."
              value={cmdQuery}
              onChange={(e) => setCmdQuery(e.target.value)}
            />
            <div className="cmd-list">
              {filteredCmds.map((c) => (
                <button
                  key={c.id}
                  className="cmd-item"
                  onClick={async () => {
                    setCmdOpen(false)
                    await c.action()
                  }}
                >
                  <div>
                    <span className="cmd-group">{c.group}</span>
                    <span>{c.label}</span>
                  </div>
                  {c.hint && <kbd>{c.hint}</kbd>}
                </button>
              ))}
              {filteredCmds.length === 0 && <div className="muted" style={{ padding: 14 }}>Nothing matched that.</div>}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
