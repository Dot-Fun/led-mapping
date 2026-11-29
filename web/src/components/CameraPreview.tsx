import React, { useEffect, useRef, useState } from 'react'

interface Props {
  cameraId: string
  alt: string
  className?: string
  online: boolean
  paused?: boolean
  intervalMs?: number
}

/**
 * Lightweight snapshot-driven live camera preview.
 *
 * Replaces long-lived HTTP/1.1 MJPEG <img> streams so browsers never exhaust their
 * 6-connection-per-origin pool when 6+ cameras are open in the fleet drawer/PIP tray,
 * automatically pauses in background tabs or during scans, and aborts hung cameras fast.
 */
export const CameraPreview: React.FC<Props> = ({
  cameraId,
  alt,
  className,
  online,
  paused = false,
  intervalMs = 350,
}) => {
  const [src, setSrc] = useState<string | null>(null)
  const [failed, setFailed] = useState(false)
  const blobUrlRef = useRef<string | null>(null)

  useEffect(() => {
    let cancelled = false
    let timer: number | null = null
    let activeAbort: AbortController | null = null

    const scheduleNext = (delay: number) => {
      if (!cancelled) {
        timer = window.setTimeout(fetchOne, delay)
      }
    }

    const fetchOne = async () => {
      if (cancelled) return
      if (!online || paused || document.hidden) {
        scheduleNext(Math.max(intervalMs, 800))
        return
      }
      const ctrl = new AbortController()
      activeAbort = ctrl
      const killTimer = window.setTimeout(() => ctrl.abort(), 2400)
      try {
        const resp = await fetch(`/api/cameras/${encodeURIComponent(cameraId)}/snapshot?t=${Date.now()}`, {
          signal: ctrl.signal,
          cache: 'no-store',
        })
        if (!resp.ok) {
          if (!cancelled) setFailed(true)
          scheduleNext(2000)
          return
        }
        const blob = await resp.blob()
        if (cancelled) return
        const nextUrl = URL.createObjectURL(blob)
        if (blobUrlRef.current) URL.revokeObjectURL(blobUrlRef.current)
        blobUrlRef.current = nextUrl
        setSrc(nextUrl)
        setFailed(false)
        scheduleNext(intervalMs)
      } catch {
        if (!cancelled) setFailed(true)
        scheduleNext(2000)
      } finally {
        window.clearTimeout(killTimer)
        if (activeAbort === ctrl) activeAbort = null
      }
    }

    // Small random stagger so multiple camera tiles don't spike simultaneously
    const jitter = Math.floor(Math.random() * 180)
    timer = window.setTimeout(fetchOne, jitter)

    return () => {
      cancelled = true
      if (timer !== null) window.clearTimeout(timer)
      activeAbort?.abort()
    }
  }, [cameraId, online, paused, intervalMs])

  useEffect(() => {
    return () => {
      if (blobUrlRef.current) {
        URL.revokeObjectURL(blobUrlRef.current)
        blobUrlRef.current = null
      }
    }
  }, [])

  if (!online || (!src && failed)) {
    return (
      <div className={`${className || ''} cam-preview-placeholder`.trim()}>
        <span>{!online ? 'Offline' : 'No frame'}</span>
      </div>
    )
  }

  return src ? (
    <img className={className} src={src} alt={alt} />
  ) : (
    <div className={`${className || ''} cam-preview-placeholder`.trim()}>
      <span>Loading...</span>
    </div>
  )
}
