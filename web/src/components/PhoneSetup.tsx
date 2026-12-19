import { memo, useCallback, useEffect, useRef, useState } from 'react'
import { QRCodeMinimal } from '@liquid-js/qrcode-generator'
import { DotfunLogo } from './DotfunLogo'
import './PhoneSetup.css'

interface InstallInfo {
  apk_available: boolean
  size_mb: number
  ipa_available: boolean
  ipa_size_mb: number
  studio_android_available: boolean
  studio_android_size_mb: number
  studio_ios_available: boolean
  studio_ios_size_mb: number
  urls: { url: string }[]
}

export function usePhoneSetup() {
  const [info, setInfo] = useState<InstallInfo>()
  const [loading, setLoading] = useState(true)
  const [request, setRequest] = useState(0)
  const refresh = useCallback(() => setRequest(n => n + 1), [])
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    let timer: number
    async function load(retry: boolean) {
      try {
        const response = await fetch('/api/install-urls', { signal, cache: 'no-store' })
        if (!response.ok) throw Error(String(response.status))
        const data: InstallInfo = await response.json()
        if (!signal.aborted) setInfo(data)
      } catch {
        if (signal.aborted) return
        if (retry) {
          timer = window.setTimeout(() => load(false), 600)
          return
        }
        setInfo(undefined)
      }
      setLoading(false)
    }
    setLoading(true)
    void load(true)
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [request])
  return { info, loading, refresh }
}

const icons = {
  Android: 'M3 16a9 9 0 0 1 18 0zM7 8 4 4m13 4 3-4M8 12v.4m8-.4v.4',
  iPhone: 'M6 2h12v20H6zM11 19h2',
  Browser: 'M2 12a10 10 0 1 1 20 0 10 10 0 1 1-20 0M2 12h20m-10-10q-9 10 0 20 9-10 0-20',
  Copy: 'M9 9h12v12H9zM6 15H3V3h12v3',
  Expand: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  Collapse: 'M3 9h6V3m6 0v6h6m0 6h-6v6m-6 0v-6H3',
  Close: 'M5 5l14 14M19 5 5 19',
}

function Icon({ path }: { path: string }) {
  return <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor"
    strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={path} /></svg>
}

const BrandedCode = memo(function BrandedCode({ url }: { url: string }) {
  const qr = new QRCodeMinimal(0, 'H')
  qr.addData(url)
  qr.make()
  const n = qr.getModuleCount()
  let dots = ''
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      if (!qr.isDark(y, x) || (y < 7 && (x < 7 || x >= n - 7)) || (x < 7 && y >= n - 7)) continue
      dots += `M${x + .24} ${y}h.52q.24 0 .24 .24v.52q0 .24-.24 .24h-.52q-.24 0-.24-.24v-.52q0-.24 .24-.24z`
    }
  }
  // Keep the wordmark inside a small central knockout and four clear modules on all edges.
  const width = Math.round(n * .13) * 2 + 1
  return <span className="phone-code" aria-hidden="true">
    <svg viewBox={`-4 -4 ${n + 8} ${n + 8}`} fill="#120e0b">
      <path d={dots} />
      {[[0, 0], [n - 7, 0], [0, n - 7]].map(([x, y]) =>
        <g key={`${x}-${y}`} transform={`translate(${x} ${y})`}>
          <rect width="7" height="7" rx=".2" />
          <rect x="1" y="1" width="5" height="5" rx=".15" fill="#fffbed" />
          <rect x="2" y="2" width="3" height="3" rx=".74" fill="#ad2d06" />
        </g>)}
      <rect x={(n - width) / 2} y={(n - 5) / 2} width={width} height="5" rx=".8" fill="#fffbed" />
    </svg>
    <span style={{ width: `${100 * Math.min(width - 1, 11) / (n + 8)}%` }}><DotfunLogo /></span>
  </span>
})

const LightWave = memo(function LightWave() {
  return <svg className="phone-wave" viewBox="0 0 432 120" preserveAspectRatio="none" aria-hidden="true">
    {Array.from({ length: 13 }, (_, row) => {
      const v = row / 12
      const points = Array.from({ length: 73 }, (_, i) =>
        `${i * 6},${(58 + 35 * Math.sin(i * .091 + v * 1.9) + 46 * (v - .5)).toFixed(1)}`)
      return <polyline key={row} points={points.join(' ')} fill="none" stroke={`hsl(${12 + v * 32} 100% 58%)`}
        strokeWidth={2.7 - v} strokeDasharray=".1 6" strokeLinecap="round" />
    })}
  </svg>
})

function origins(info?: InstallInfo) {
  const hosts = new Set<string>()
  for (const { url } of info?.urls ?? []) {
    if (!/^https?:\/\/[^/?#@\\\s]{1,260}\/(cam|install)$/.test(url)) continue
    try {
      const host = new URL(url)
      if (!/^(localhost|127\..*|\[::1\])$/.test(host.hostname)) hosts.add(host.origin)
    } catch { /* Ignore an unusable interface while keeping the remaining options. */ }
  }
  return [...hosts]
}

type PhoneTab = 'studio' | 'camera'
const PHONE_TAB_KEY = 'ledmap.phone-setup-tab'

function savedPhoneTab(): PhoneTab {
  try {
    return window.localStorage.getItem(PHONE_TAB_KEY) === 'studio' ? 'studio' : 'camera'
  } catch {
    return 'camera'
  }
}

function rememberPhoneTab(tab: PhoneTab) {
  try {
    window.localStorage.setItem(PHONE_TAB_KEY, tab)
  } catch {
    // Private browsing can deny localStorage. The modal still works for this session.
  }
}

function targets(origin: string, info: InstallInfo, tab: PhoneTab) {
  const web = origin.startsWith('https:') ? origin + '/cam' : ''
  if (tab === 'studio') {
    return [
      { name: 'Studio Android', icon: icons.Android,
        url: origin + '/install?app=studio&platform=android',
        hint: info.studio_android_available
          ? `Install the Studio controller (${info.studio_android_size_mb} MB). No camera permission required.`
          : 'Studio controller APK is not built on this server. Use Studio Web or build android-studio-client.' },
      { name: 'Studio iPhone', icon: icons.iPhone,
        url: origin + '/install?app=studio&platform=ios',
        hint: info.studio_ios_available
          ? `Install the Studio controller (${info.studio_ios_size_mb} MB). No camera permission required.`
          : 'Open Studio Web in Safari. A signed Studio iPhone IPA is not available on this server yet.' },
      { name: 'Studio Web', icon: icons.Browser, url: origin + '/?touch=1',
        hint: 'Open the touch controller in a mobile browser. No install, camera permission, or local rendering.' },
    ]
  }
  return [
    { name: 'Android APK', icon: icons.Android, url: info.apk_available ? origin + '/install?platform=android' : web,
      hint: info.apk_available ? `Install LEDMap Cam (${info.size_mb} MB), then open it on your phone.` : web
        ? 'No APK on this server. Scan to use the browser camera.' : 'No APK on this server.' },
    { name: 'iPhone', icon: icons.iPhone, url: info.ipa_available || web ? origin + '/install?platform=ios' : '',
      hint: info.ipa_available ? `${web ? 'Use Safari or install' : 'Download'} the iPhone app (${info.ipa_size_mb} MB).`
        : web ? 'Use Web Cam in Safari. This server has no signed iPhone app.' : 'Choose an HTTPS address for Safari.' },
    { name: 'Web Cam', icon: icons.Browser, url: web,
      hint: web ? 'Open the camera in your browser. No install needed.' : 'The browser camera needs an HTTPS address.' },
  ]
}

type PhoneProps = ReturnType<typeof usePhoneSetup> & { onClose: () => void }

export function PhoneSetup({ info, loading, refresh, onClose }: PhoneProps) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [host, setHost] = useState('')
  const [active, setActive] = useState(0)
  const [tab, setTab] = useState<PhoneTab>(savedPhoneTab)
  const [zoom, setZoom] = useState(false)
  const [auto, setAuto] = useState(false)
  const [status, setStatus] = useState('')
  const hosts = origins(info)
  const origin = hosts.includes(host) ? host : hosts[0]
  const codes = auto && tab === 'camera'
    ? [{ name: 'Auto-detect phone', icon: icons.iPhone, url: origin + '/install',
        hint: 'Share one code for Android and iPhone. The install page opens the right camera setup for each device.' }]
    : info && origin ? targets(origin, info, tab) : []

  function switchTab(next: PhoneTab) {
    setTab(next)
    rememberPhoneTab(next)
    setActive(0)
    setZoom(false)
    setAuto(false)
    setStatus('')
  }

  function showAll() {
    setZoom(false)
    setAuto(false)
    setStatus('')
  }

  useEffect(() => {
    const element = dialog.current!
    element.showModal()
    refresh()
    return () => element.close()
  }, [refresh])

  async function copy(link: HTMLAnchorElement) {
    try {
      await navigator.clipboard.writeText(link.href)
      setStatus('Link copied.')
    } catch {
      window.getSelection()?.selectAllChildren(link)
      setStatus('Link selected. Use your device’s Copy command.')
    }
  }

  return <dialog className="phone-setup" ref={dialog} aria-labelledby="phone-title"
    onCancel={onClose}
    onClick={e => { if (e.target === dialog.current) onClose() }}
    onKeyDown={e => {
      e.stopPropagation()
      if (zoom && e.key === 'Escape') {
        e.preventDefault()
        showAll()
      }
    }}>
    <div className="phone-content">
      <div className="phone-banner">
        <LightWave />
        <button aria-label="Close phone setup" onClick={onClose}><Icon path={icons.Close} /></button>
        <div><DotfunLogo height={19} /> Phone setup</div>
        <h2 id="phone-title">Scan to connect</h2>
        <p>Choose a Studio controller or a camera app. Studio Web works instantly in a mobile browser.</p>
      </div>
      {origin ? <>
        <label className="phone-host">Studio address
          <select value={origin} onChange={e => { setHost(e.target.value); setStatus('') }}>
            {hosts.map(h => <option key={h} value={h}>{h.includes('.ts.net') ? 'Tailnet · ' : ''}{h}</option>)}
          </select>
        </label>
        {!zoom && <div className="phone-tabs" role="tablist" aria-label="Phone app type">
          <button role="tab" aria-selected={tab === 'studio'} onClick={() => switchTab('studio')}>Studio</button>
          <button role="tab" aria-selected={tab === 'camera'} onClick={() => switchTab('camera')}>Cam app</button>
        </div>}
        <div className={zoom ? 'phone-codes enlarged' : 'phone-codes'}>
          {codes.map(({ name, icon, url, hint }, i) => {
            const label = zoom ? 'Show all codes' : `Enlarge ${name} QR code`
            const toggle = zoom ? showAll : () => { setActive(i); setZoom(true); setStatus('') }
            return <section className={auto || active === i ? 'current' : ''} key={name}>
              <h3><Icon path={icon} />{name}
                {(url || zoom) && <button onClick={toggle} aria-label={label}><Icon path={zoom ? icons.Collapse : icons.Expand} /></button>}
              </h3>
              {url && <button className="phone-plate" aria-label={label} onClick={toggle}><BrandedCode url={url} /></button>}
              <p>{hint}</p>
              {url && <div className="phone-link">
                <a href={url} target="_blank" rel="noreferrer" title={url}>{url}</a>
                <button aria-label={`Copy ${name} link`} onClick={e => copy(e.currentTarget.previousElementSibling as HTMLAnchorElement)}>
                  <Icon path={icons.Copy} />
                </button>
              </div>}
            </section>
          })}
        </div>
      </> : <p role="status">{loading ? 'Finding Studio addresses…' : info
        ? 'No phone address available. Enable LAN HTTPS or Tailnet access on the Studio server.'
        : 'Could not reach Studio. Check the connection and try again.'}</p>}
      <div className="phone-footer">
        <span role="status">{status || (origin && !zoom ? 'Select a code to enlarge it.' : '')}</span>
        {origin && tab === 'camera' && <button onClick={zoom ? showAll : () => { setZoom(true); setAuto(true); setStatus('') }}>
          {zoom ? 'Show all codes' : 'Auto-detect QR'}
        </button>}
        <button onClick={refresh} disabled={loading}>{loading ? 'Loading…' : origin ? 'Refresh' : 'Retry'}</button>
      </div>
    </div>
  </dialog>
}
