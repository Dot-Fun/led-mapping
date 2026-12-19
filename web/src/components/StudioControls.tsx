import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { EffectState, LEDGroup } from '../types'
import { Icon } from './Icon'

export type Workspace = 'studio' | 'console' | 'immersion'
export type DrawerMode = 'field' | 'effects' | 'scan' | 'cameras' | 'controllers' | 'closed' | 'audio'
export const touch = new URLSearchParams(location.search).get('touch') === '1'
export const studioClient = new URLSearchParams(location.search).get('client') === '1'

function ServerBadge({ connected }: { connected: boolean }) {
  const bridge = (window as Window & {
    webkit?: { messageHandlers?: { ledmapBridge?: { postMessage: (action: string) => void } } }
  }).webkit?.messageHandlers?.ledmapBridge
  const host = location.hostname
  const label = <><Icon name="desktop" /><span>{host.endsWith('.ts.net') ? host.split('.')[0] : host}
    {!connected && ' · Reconnecting'}</span></>
  return bridge
    ? <button className="server" onClick={() => bridge.postMessage('switchServer')}
        title={'Switch Server · ' + location.origin} aria-label={'Switch server · ' + host}>{label}<Icon name="down" size={12} /></button>
    : <span className="server" title={location.origin}>{label}</span>
}

export function HeaderTools({ workspace, select, connected, cues, toggleCues, search, openPhoneSetup, children }: {
  workspace: Workspace; select: (mode: Workspace) => void; connected: boolean; cues: boolean
  toggleCues: () => void; search: () => void; openPhoneSetup: () => void; children: ReactNode
}) {
  const [open, setOpen] = useState(false)
  const tools = useRef<HTMLDivElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!open) return
    const dismiss = (e: Event) => {
      if (!tools.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', dismiss)
    document.addEventListener('focusin', dismiss)
    return () => {
      document.removeEventListener('pointerdown', dismiss)
      document.removeEventListener('focusin', dismiss)
    }
  }, [open])

  return <div className="header-tools" ref={tools} onKeyDown={e => {
    if (open && e.key === 'Escape') {
      e.preventDefault()
      setOpen(false)
      toggle.current?.focus()
    }
  }}>
    <button ref={toggle} className="tools-toggle" aria-expanded={open} aria-controls="studio-tools"
      aria-label="Workspaces and controls" title="Workspaces and controls" onClick={e => {
        e.currentTarget.focus()
        setOpen(v => !v)
      }}>
      <span>{workspace}</span><Icon name="more" size={19} />
    </button>
    <div id="studio-tools" onClick={e => {
      if (open && (e.target as Element).closest('button')) {
        setOpen(false)
        toggle.current?.focus()
      }
    }}>
      <nav className="workspace-switch" aria-label="Workspace">
        {(['studio','console','immersion'] as const).map(mode =>
          <button key={mode} aria-pressed={workspace === mode} title={mode} aria-label={mode} onClick={() => select(mode)}>
            <Icon name={mode} /><span>{mode}</span>
          </button>
        )}
      </nav>
      {children}
      <div className="utilities">
        <ServerBadge connected={connected} />
        <button className="install-btn" aria-label="Install phone apps" title="Install Studio or camera apps by QR code" onClick={openPhoneSetup}>
          <Icon name="phone" /><span>Phone QR</span>
        </button>
        <button className="sfx-btn" aria-label="Sound cues" aria-pressed={cues} onClick={toggleCues}
          title={(cues ? 'Mute' : 'Enable') + ' sound cues for scans and selections on this device'}>
          <Icon name={cues ? 'speaker' : 'silent'} /><span>Sound cues</span>
        </button>
        <button className="command" aria-label="Search commands" title="Search commands (⌘K)" onClick={search}>
          <Icon name="search" /><kbd>⌘K</kbd>
        </button>
      </div>
    </div>
  </div>
}

export function InspectorTabs({ drawer, select, audio, field }: {
  drawer: DrawerMode; select: (tab: DrawerMode) => void; audio: boolean; field: boolean
}) {
  return <nav className="inspector-tabs" aria-label="Inspector">
    {([
      ['effects', 'layers', 'Design'], ['scan', 'scan', 'Map'], ['cameras', 'cam', 'Devices'],
      ['audio', 'audio', 'Audio'], ['field', 'field', 'Field'],
    ] as const).map(([id, icon, name]) => {
      const active = drawer === id || (id === 'cameras' && drawer === 'controllers')
      return <button key={id} aria-pressed={active} onClick={() => select(active ? 'closed' : id)}>
        <Icon name={icon} />{name}
        {((id === 'audio' && audio) || (id === 'field' && field)) && <i />}
      </button>
    })}
  </nav>
}

export function Layers({ groups, selected, total, solo, mixer, choose, play, patch, copy, add, disabled }: {
  groups: LEDGroup[]; selected?: string; total: number; solo?: string; mixer: boolean; disabled: boolean
  choose: (id: string | null) => void; play: (id?: string) => void; copy: () => void; add: () => void
  patch: (id: string, patch: Partial<LEDGroup>, immediate?: boolean) => void
}) {
  return <section className="layers" aria-label="Scene layers">
    <div className="rail-label">Scene layers<button title="New layer" aria-label="New layer" onClick={add}><Icon name="plus" size={14} /></button></div>
    <button className="layer-name" aria-pressed={!selected} onClick={() => choose(null)}>
      <Icon name="layers" />All LEDs<small>{total.toLocaleString()}</small>
    </button>
    {groups.map(group => <div key={group.id} className="layer">
      <div className="layer-row" data-selected={selected === group.id}>
        <button className="layer-name" onClick={() => choose(group.id)}>
          <i style={{ backgroundColor: group.color }} /><span>{group.name}</span><small>{group.led_ids.length.toLocaleString()}</small>
        </button>
        <button className="solo" aria-label={'Solo ' + group.name} title={'Solo ' + group.name} aria-pressed={solo === group.id}
          disabled={disabled} onClick={() => play(solo === group.id ? undefined : group.id)}>S</button>
        <button title={(group.enabled ? 'Mute ' : 'Unmute ') + group.name} aria-label={'Mute ' + group.name} aria-pressed={!group.enabled}
          onClick={() => patch(group.id, { enabled: !group.enabled }, true)}><Icon name={group.enabled ? 'eye' : 'mute'} size={15} /></button>
      </div>
      {mixer && <div className="layer-mix">
        <label>Level<input aria-label={group.name + ' brightness'} type="range" min="0.05" max="1" step="0.01" value={group.brightness}
          onChange={e => patch(group.id, { brightness: e.target.valueAsNumber })} /><output>{Math.round(group.brightness * 100)}%</output></label>
        <label>Speed<input aria-label={group.name + ' speed'} type="range" min="0.1" max="3" step="0.01" value={Number(group.params.speed ?? 1)}
          onChange={e => patch(group.id, { params: { speed: e.target.valueAsNumber } })} /><output>{Number(group.params.speed ?? 1).toFixed(2)}×</output></label>
      </div>}
    </div>)}
    {groups.length ? <>
      <button className="rail-action" disabled={disabled} onClick={() => play()}><Icon name="layers" />Play all layers</button>
      <button className="rail-copy" onClick={copy} title="Copy layer definitions, LED IDs and mode parameters as JSON">Copy for agent</button>
    </> : <button className="rail-action" onClick={add}><Icon name="plus" />Create a layer</button>}
  </section>
}

export function Transport({ state, name, scanning, paint, simulation, toggle, clock, update, showMode, onPaint, children }: {
  state: EffectState | null; name?: string; scanning: boolean; paint: boolean; simulation: boolean
  toggle: () => void; clock: (action: 'pause' | 'resume' | 'step' | 'reset') => void
  update: (patch: Partial<EffectState>) => void; showMode: () => void; onPaint: () => void; children: ReactNode
}) {
  const speed = state?.master_speed ?? 1
  const brightness = state?.brightness ?? 0.75
  return <footer className="transport">
    <div className="playback">
      <button className="run-btn" disabled={scanning || !state} onClick={toggle} title="Play or stop the current mode (Space)">
        <Icon name={state?.running ? 'stop' : 'play'} />{state?.running ? 'Stop' : 'Play'}
      </button>
      <button disabled={!state?.running} onClick={() => clock(state?.paused ? 'resume' : 'pause')}
        aria-label={state?.paused ? 'Resume' : 'Pause'} title={state?.paused ? 'Resume' : 'Pause'}>
        <Icon name={state?.paused ? 'play' : 'pause'} />
      </button>
      <button disabled={!state?.running} onClick={() => clock('step')} aria-label="Step one frame" title="Step one frame"><Icon name="step" /></button>
      <button disabled={!state?.running} onClick={() => clock('reset')} aria-label="Restart animation" title="Restart animation"><Icon name="reset" /></button>
      <button className="playing-mode" onClick={showMode}><span>{name || 'Design'}</span><Icon name="down" size={13} /></button>
    </div>
    {children}
    <button className="paint-action" aria-pressed={paint} title="Paint unmapped LEDs (P)" disabled={scanning || simulation} onClick={onPaint}>
      {paint ? 'Stop Paint' : 'Paint'}<kbd>P</kbd>
    </button>
    <div className="master">
      <b>Master</b>
      <label>Brightness<output>{Math.round(brightness * 100)}%</output>
        <input aria-label="Master brightness" type="range" min="0.05" max="1" step="0.01" disabled={!state} value={brightness}
          onChange={e => update({ brightness: e.target.valueAsNumber })} />
      </label>
      <label>Speed<output>{speed.toFixed(2)}×</output>
        <input aria-label="Master speed" type="range" min="0.1" max="3" step="0.1" disabled={!state} value={speed}
          onChange={e => update({ master_speed: e.target.valueAsNumber })} />
      </label>
    </div>
  </footer>
}
