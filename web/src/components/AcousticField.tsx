import { useEffect, useRef, useState } from 'react'
import type { AcousticMic, AcousticOverlayProps, FieldMode, FieldState } from '../acoustic'
import './AcousticField.css'

const pct = (n: number) => Math.round(100 * n) + '%'

export function useField(open: boolean, project?: string, showOverlay = false, openInspector?: () => void) {
  const detailed = open || showOverlay
  const [state, setState] = useState<FieldState>()
  const [error, setError] = useState('')
  const [selected, select] = useState<string | null>(null)
  const [mode, setMode] = useState<FieldMode>('inspect')
  const [kind, setKind] = useState('walk')
  const [preview, setPreview] = useState(false)
  const [summary, setSummary] = useState<Pick<FieldState, 'settings'> & {
    mics: Pick<AcousticMic, 'online' | 'activity'>[]
  }>()
  useEffect(() => {
    select(null)
    setMode('inspect')
    setPreview(false)
    setError('')
  }, [project, state?.simulation])
  useEffect(() => {
    if (!open) {
      setMode('inspect')
      setPreview(false)
    }
  }, [open])
  useEffect(() => {
    setState(undefined)
    setSummary(undefined)
    if (!project) return
    let ws: WebSocket
    let retry: number
    let active = true
    function connect() {
      ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/acoustic' + (detailed ? '' : '?compact=true'))
      ws.onmessage = e => {
        const next: FieldState = JSON.parse(e.data)
        if (!active || next.project !== project) return
        if (detailed) setState(next)
        else setSummary(next)
      }
      ws.onclose = () => {
        if (!active) return
        setState(undefined)
        setSummary(undefined)
        retry = window.setTimeout(connect, 1500)
      }
    }
    connect()
    return () => { active = false; clearTimeout(retry); ws.close() }
  }, [detailed, project])

  async function send(body: object, calibration = false) {
    setError('')
    try {
      const r = await fetch('/api/acoustic' + (calibration ? '/calibrate' : ''), {
        method: calibration ? 'POST' : 'PATCH', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project, ...body }),
      })
      const data = await r.json()
      if (!r.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Check the field settings.')
      if (!calibration) setState(data)
      return true
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Studio is unavailable.')
      return false
    }
  }
  const patch = (settings: Partial<FieldState['settings']>) => send({ settings })
  const edit = (controller: string, microphone: object) => send({ controller, microphone })
  const action = (action: string, controller?: string) => send({ action, controller }, true)
  const mic = state?.mics.find(m => m.id === selected)
  const overlay: AcousticOverlayProps | undefined = open && state && state.project === project && !preview ? {
    mics: state.mics, marks: state.marks, mode, selected,
    onSelect: id => { select(id === selected ? null : id); setMode('inspect') },
    onPoint: async (x,z) => {
      const point = [x,z]
      if (mode === 'place' && mic && await edit(mic.id, {point})) setMode('inspect')
      if (mode === 'walk' && await send({action:'mark',point,kind},true)) navigator.vibrate?.(25)
      if (mode === 'simulate') {
        await send({action:'simulate',point},true)
      }
    },
  } : undefined
  const projection = showOverlay && state && state.project === project ? {
    mics: state.mics, selected, enabled: state.settings.enabled,
    onSelect: (id: string) => {
      select(id)
      setMode('inspect')
      openInspector?.()
    },
  } : undefined
  return {state, summary: detailed ? state : summary, mic, select, mode, setMode, kind, setKind, preview, setPreview, overlay, projection, patch, edit, action,
    error: error || (state ? state.error : 'Connecting to Studio…')}
}
type Field = ReturnType<typeof useField>

export function FieldButton({field, open, onClick}: {field:Field,open:boolean,onClick:()=>void}) {
  const mics = field.summary?.mics ?? []
  const enabled = field.summary?.settings.enabled
  return <button className={'hud-audio field-button' + (enabled ? ' enabled' : '')} aria-pressed={open}
    onClick={onClick} title="Acoustic Field">
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
      <circle cx="12" cy="12" r="2" fill="currentColor"/><path d="M8 7a6.4 6.4 0 0 0 0 10M16 7a6.4 6.4 0 0 1 0 10M5 4a10.6 10.6 0 0 0 0 16M19 4a10.6 10.6 0 0 1 0 16"/>
    </svg>
    Sound map {enabled ? <><span>{mics.filter(m=>m.online).length}/{mics.length}</span>
      <i style={{width:pct(Math.max(0,...mics.map(m=>m.activity)))}}/></> : <small>Off</small>}
  </button>
}

function Slider({name,value,onChange,min=0,max=1,unit=''}: {
  name:string,value:number,onChange:(n:number)=>void,min?:number,max?:number,unit?:string
}) {
  const [draft,setDraft] = useState<number>()
  const n = draft ?? value
  const commit = () => {
    if (draft === undefined) return
    onChange(draft)
    setDraft(undefined)
  }
  useEffect(() => {
    if (draft === undefined) return
    const timer = window.setTimeout(commit, 250)
    return () => clearTimeout(timer)
  },[draft])
  return <label className="field-slider">{name}
    <input type="range" min={min} max={max} step={max>5 ? .25 : .01} value={n}
      onChange={e=>setDraft(e.currentTarget.valueAsNumber)} onBlur={commit} onPointerUp={commit}/>
    <output>{unit ? +n.toFixed(2)+unit : pct(n)}</output>
  </label>
}

function Meter({mic}: {mic:AcousticMic}) {
  return <span className="field-meter" aria-hidden="true">
    {Array.from({length:16}, (_,i)=><i key={i} style={{height:pct(Math.max(.08,mic.bands[i]??0))}}/>)}
  </span>
}

function Inspector({field, mic}: {field:Field,mic:AcousticMic}) {
  const inspector = useRef<HTMLElement>(null)
  useEffect(() => { inspector.current?.scrollIntoView({block:'start'}) }, [])
  const [history,setHistory] = useState<number[]>([])
  useEffect(()=>{ setHistory(h=>[...h.slice(-59),mic.level]) },[mic])
  const solo = field.state?.solo === mic.id
  const edit = (changes:object) => field.edit(mic.id,changes)
  return <section className="field-inspector" ref={inspector}>
    <div className="field-line field-name"><strong title={mic.name}>{mic.name}</strong><button onClick={()=>{field.select(null); field.setMode('inspect')}}>Close</button></div>
    <p>{mic.position === 'missing' ? 'No reliable string start. Place this box on the map.' :
      mic.position === 'estimated' ? 'Estimated from a nearby LED. Check the box position.' :
      mic.position === 'manual' ? 'Placed by hand' : 'Located at LED 0'}</p>
    <div className="field-history" aria-label="Recent sound level">
      {history.map((v,i)=><i key={i} style={{height:pct(Math.max(.03,v))}}/>)}
      <b style={{bottom:pct(mic.background)}}/>
    </div>
    <div className="field-line"><small>Level {pct(mic.level)} · Floor {pct(mic.background)}</small>
      <small>{field.state?.simulation ? 'Simulated input' : mic.pps+' pkt/s · '+(mic.age_ms == null ? '—' : Math.round(mic.age_ms)+' ms')}</small></div>
    <Slider name="Sensitivity" value={mic.sensitivity} max={2} onChange={sensitivity=>edit({sensitivity})}/>
    <Slider name="Spread" value={mic.spread} min={.25} max={3} unit="×" onChange={spread=>edit({spread})}/>
    <div className="field-line">
      <button aria-pressed={mic.muted} onClick={()=>edit({muted:!mic.muted})}>{mic.muted?'Unmute':'Mute'}</button>
      <button aria-pressed={solo} disabled={mic.muted || !field.state?.settings.enabled} onClick={()=>field.action('solo',solo?undefined:mic.id)}>Solo</button>
      {!field.state?.simulation && <button disabled={!field.state?.settings.enabled} onClick={()=>field.action('reset',mic.id)}>Relearn</button>}
      <button aria-pressed={field.mode==='place'} onClick={()=>{field.setPreview(false);field.setMode(field.mode==='place'?'inspect':'place')}}>Place</button>
    </div>
    <div className="field-line">
      <button onClick={()=>{edit({installed:false});field.select(null);field.setMode('inspect')}}>No mic on this box</button>
      {mic.position==='manual' && <button onClick={()=>edit({point:null})}>Use string start</button>}
    </div>
  </section>
}

export function FieldPanel({field:f,hasMap,simulate,play,current}:{
  field:Field,hasMap:boolean,simulate:()=>void,play:(id:string)=>void,current?:string
}) {
  const {state:s,mode,mic}=f
  const panel = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (mode !== 'inspect' || f.preview) panel.current?.scrollIntoView({block:'start'})
  }, [mode, f.preview])
  if (!s) return <p role="status">{f.error || 'Loading microphones…'}</p>
  const cfg=s.settings
  const online=s.mics.filter(m=>m.online)
  const learning=Math.ceil(Math.max(0,...online.map(m=>m.learning)))
  const mark=s.marks.at(-1)
  const changeMode=(next:FieldMode)=>{ f.setPreview(false);f.setMode(mode===next?'inspect':next) }
  return <div className="field-panel" ref={panel}>
    <div className="field-line">
      <h2>Acoustic Field</h2>
      <button role="switch" aria-checked={cfg.enabled} aria-label="Enable acoustic field" onClick={()=>{
        f.setMode('inspect');void f.patch({enabled:!cfg.enabled})
      }}>{cfg.enabled?'On':'Off'}</button>
    </div>
    <p role="status">{s.simulation ? cfg.enabled ? 'Simulation · Hardware output off' : 'Turn on the field to simulate sound. Hardware output is off.' :
      !cfg.enabled ? 'Turn on the field to listen for WLED Audio Sync. Only levels and frequency bands are used.' :
      learning?'Learning background · '+learning+' s':online.length?online.length+' of '+s.mics.length+' listening':'Waiting for WLED Audio Sync · Send mode'}</p>
    {f.error && <p className="field-warning" role="alert">{f.error}</p>}
    {!hasMap && <p className="field-warning">Solve a 3D map to place microphones and preview activity.</p>}
    {s.solo && <button onClick={()=>f.action('solo')}>Solo active · Listen to all</button>}
    <div className="field-line field-actions">
      <button aria-pressed={!f.preview} disabled={!hasMap} onClick={()=>{f.setMode('inspect');f.setPreview(false)}}>Sound map</button>
      <button aria-pressed={f.preview} onClick={()=>{f.setMode('inspect');f.setPreview(true)}}>Live LEDs</button>
      {s.simulation ? <button aria-pressed={mode==='simulate'} disabled={!hasMap||!cfg.enabled} onClick={()=>changeMode('simulate')}>Simulate</button> :
        <button disabled={!hasMap||!cfg.enabled} aria-pressed={mode==='walk'} onClick={()=>changeMode('walk')}>Walk test</button>}
    </div>
    {mode==='simulate' && <p>Tap or drag near a pin to simulate sound.</p>}
    {mode==='inspect' && !f.preview && !mic && <p>Light follows local sound. Quiet areas can still have people in them.</p>}
    {mode==='place' && <p>Tap the map to place {mic?.name}. Taps near an LED snap to it.</p>}
    {mode==='walk' && <section>
      <div className="field-line"><select aria-label="Test sound" value={f.kind} onChange={e=>f.setKind(e.target.value)}>
        <option value="walk">Walking</option><option value="voice">Conversation</option><option value="clap">Clapping</option><option value="music">Music only</option>
      </select><button onClick={()=>f.action('clear')}>Clear tests</button></div>
      <p>Make the sound, then tap your location within two seconds. Unmarked areas are untested.</p>
      {mark && <details open><summary>{s.marks.length} tests · Latest {mark.kind} · {mark.result}</summary>
        {s.marks.slice().reverse().map((m,i)=><p key={i}>#{s.marks.length-i} {m.kind} · {m.result} · {Object.entries(m.peaks).map(([id,v])=>
          (s.mics.find(m=>m.id===id)?.name??id)+' '+pct(v)).join(', ')}</p>)}
      </details>}
    </section>}
    {mic && <Inspector key={mic.id} field={f} mic={mic}/>}
    <h3>Microphones</h3>
    {s.mics.length > 0 && !mic && mode === 'inspect' && <p>Select a box to position, tune or exclude it.</p>}
    {!s.mics.length && <p>No active microphones. Check the selected controllers and setup below.</p>}
    {s.mics.map(m=><button key={m.id} className="field-row" aria-pressed={m.id===mic?.id} onClick={()=>{
      f.select(mic?.id===m.id?null:m.id);f.setMode('inspect')
    }}>
      <span title={m.name}>{m.name}</span><Meter mic={m}/>
      <small>{m.muted?'Muted':m.position==='missing'?'Place on map':!cfg.enabled?m.position:!m.online?'Offline':
        m.learning?Math.ceil(m.learning)+' s':pct(m.activity)}</small>
    </button>)}
    <h3>Response</h3>
    <Slider name="Sensitivity" value={cfg.sensitivity} onChange={sensitivity=>f.patch({sensitivity})}/>
    {!s.simulation && <Slider name="Music filter" value={cfg.suppression} onChange={suppression=>f.patch({suppression})}/>}
    <Slider name="Strength" value={cfg.strength} onChange={strength=>f.patch({strength})}/>
    <Slider name="Spread" value={cfg.spread} min={.25} max={3} unit="×" onChange={spread=>f.patch({spread})}/>
    <Slider name="Fade" value={cfg.release} min={.25} max={15} unit=" s" onChange={release=>f.patch({release})}/>
    <h3>{s.simulation ? 'Preview a show' : 'Play on live LEDs'}</h3>
    <div className="field-line">{[['living_forest','Living Forest'],['echoes','Echoes'],['fireflies','Fireflies']].map(([id,label])=>
      <button disabled={!hasMap} aria-pressed={current===id} key={id} onClick={()=>play(id)}>{label}</button>)}</div>
    <details><summary>Setup & calibration</summary>
      <p>Use matching fixed gain with AGC off. Set each WLED microphone to Audio Sync Send. Turning Field off stops reception in Studio only.</p>
      <form className="field-line" onSubmit={e=>{e.preventDefault();f.patch({port:Number(new FormData(e.currentTarget).get('port'))})}}>
        <label>UDP port <input key={cfg.port} required name="port" type="number" min={1024} max={65535} defaultValue={cfg.port}/></label>
        <button>Apply</button>
      </form>
      {!s.simulation && <button disabled={!cfg.enabled} onClick={()=>f.action('reset')}>Relearn background</button>}
      {!s.simulation && <button onClick={simulate}>Switch Studio to simulation</button>}
      {s.excluded.map(c=><button key={c.id} onClick={()=>f.edit(c.id,{installed:true})}>Add {c.name}</button>)}
    </details>
  </div>
}
