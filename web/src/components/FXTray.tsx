import { useEffect, useMemo, useRef, useState } from 'react'
import type { EffectMeta } from '../types'
import './FXTray.css'

interface Props {
  effects: EffectMeta[]
  activeId?: string
  disabled?: boolean
  consoleMode?: boolean
  onSelect: (effect: EffectMeta) => void
  onEdit?: (id: string) => void
  onCopy?: (id: string) => void
}

// Rows of fx-preview.webp contain 12 frames sampled from each shader on the review scene.
const previewRows = [
  'scene:icy_shooting_stars', 'custom:aetheria_symphony', 'custom:aureate_manifold', 'custom:aurora_veil',
  'custom:chromatic_plane', 'custom:diophantine_q', 'custom:erdos_progressions', 'custom:eternal_sunset',
  'custom:exotic_sphere', 'custom:free_factors', 'custom:hilbert_smith', 'custom:hodge_cycles',
  'custom:kakeya_waves', 'custom:kerr_censorship', 'custom:limit_cycles', 'custom:mahler_volume',
  'custom:midsummer_synchrony', 'custom:navier_turing', 'custom:nebula_aeterna', 'custom:pi_exponent',
  'custom:pixie_dust', 'custom:sahasrara', 'custom:selmer_rank', 'custom:seraphim_cathedral',
  'custom:simplex_path', 'custom:sound_bath', 'custom:subexponential_sat', 'custom:tensor_spectrum',
  'custom:thompson_f', 'custom:unique_games', 'custom:zeta_zero_free', 'group_show', 'plane_corridor',
  'sweep_plane', 'expanding_sphere', 'plasma_3d', 'helix_vortex', 'rising_embers', 'axis_test',
  'living_forest', 'echoes', 'fireflies', 'custom:cosmic_christmas',
  'custom:crown_flash', 'custom:white_is_stillness', 'custom:slipped_solid', 'custom:burning_through',
]
const compare = new Intl.Collator('en', { numeric: true, sensitivity: 'base' }).compare
const scopes = { builtin: 'Built-in', scene: 'Scene', custom: 'Custom' }
const isField = (e: EffectMeta) => ['living_forest', 'echoes', 'fireflies'].includes(e.id)
const scope = (e: EffectMeta) => isField(e) ? 'Field' : scopes[e.scope ?? 'builtin']

export function FXPreview({ effect, className = '' }: {
  effect?: Pick<EffectMeta, 'id'> | null
  className?: string
}) {
  const row = effect ? previewRows.indexOf(effect.id) : -1
  if (row < 0) return <span aria-hidden className={`fx-code ${className}`}>&lt;/&gt;</span>
  return <span aria-hidden className={`fx-swatch ${className}`} style={{
    backgroundPositionY: 100 * row / (previewRows.length - 1) + '%',
  }} />
}

function matching(effects: EffectMeta[], query: string, category = 'All') {
  const terms = query.trim().toLowerCase().split(/\s+/)
  return effects.filter(e => {
    const source = scopes[e.scope ?? 'builtin']
    if (category !== 'All' && source !== category && scope(e) !== category) return false
    const text = [e.name, e.id, scope(e), source, ...Object.keys(e.defaults)].join(' ').toLowerCase()
    return terms.every(t => text.includes(t))
  })
}

const rowStep = 40
const bankSize = 6
const pref = 'dotfun_ledmap_fx_rows'

export function FXTray({ effects, activeId, disabled, consoleMode, onSelect, onEdit, onCopy }: Props) {
  const [query, setQuery] = useState('')
  const [banks, setBanks] = useState(!!consoleMode)
  const [bank, setBank] = useState(0)
  const [gallery, setGallery] = useState(false)
  const [filter, setFilter] = useState('')
  const [category, setCategory] = useState('All')
  const library = useRef<HTMLDialogElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const drag = useRef<{ y: number; rows: number }>()
  const [height, setHeight] = useState(() => {
    try { return Number(localStorage.getItem(pref)) || 0 } catch { return 0 }
  })
  const [expanded, setExpanded] = useState(false)
  const [limit, setLimit] = useState(0)
  const sorted = useMemo(() => [...effects].sort((a, b) => compare(a.name, b.name)), [effects])
  const hits = useMemo(() => matching(sorted, query), [sorted, query])
  const results = useMemo(() => matching(sorted, filter, category), [sorted, filter, category])
  const pages = Math.max(1, Math.ceil(hits.length / bankSize))
  const page = Math.min(bank, pages - 1)
  const visible = banks ? hits.slice(page * bankSize, (page + 1) * bankSize) : hits
  const rows = Math.max(1, expanded ? limit : Math.min(limit, height || (innerHeight <= 715 ? 2 : 3)))
  const full = rows === limit

  useEffect(() => setBanks(!!consoleMode), [consoleMode])
  useEffect(() => {
    if (!list.current || banks || !effects.length) { setLimit(0); return }
    const el = list.current
    const size = () => {
      const columns = getComputedStyle(el).gridTemplateColumns.split(' ').length
      const available = el.clientHeight + el.getBoundingClientRect().top - 290
      setLimit(Math.max(1, Math.min(Math.ceil(effects.length / columns), Math.floor((available + 4) / rowStep))))
    }
    const observer = new ResizeObserver(size)
    observer.observe(el)
    window.addEventListener('resize', size)
    return () => { observer.disconnect(); window.removeEventListener('resize', size) }
  }, [banks, effects.length])

  useEffect(() => {
    if (query) { list.current?.scrollTo(0, 0); setBank(0); return }
    const i = sorted.findIndex(e => e.id === activeId)
    setBank(Math.max(0, Math.floor(i / bankSize)))
    // Only reveal after the tray's measured height is applied, so its first row stays visible when possible.
    if (!banks && limit) list.current?.querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'nearest' })
  }, [activeId, query, banks, effects.length, limit])

  function resize(n: number) {
    const value = n === 0 ? 0 : Math.max(1, Math.min(n, limit))
    setExpanded(false)
    setHeight(value)
    try { localStorage.setItem(pref, String(value)) } catch { /* private window */ }
  }

  function tile(e: EffectMeta, details = false) {
    return <button key={e.id} className="fx-mode" disabled={disabled} aria-pressed={activeId === e.id}
      title={e.name + ' · ' + scope(e) + '\n' + e.description}
      onClick={() => { library.current?.close(); onSelect(e) }}>
      <FXPreview effect={e} />
      <span className="fx-name">{e.name}{details && <span>{e.description}</span>}</span>
      <small>{scope(e)}</small>
    </button>
  }

  return <section className="fx-tray" aria-label="Effects">
    {!banks && <div className="fx-grip" role="separator" tabIndex={0} aria-label="Effects tray height"
      aria-orientation="horizontal" aria-controls="fx-list" aria-valuemin={1} aria-valuenow={rows} aria-valuemax={limit || 1}
      aria-valuetext={rows + (rows === 1 ? ' row' : ' rows')} title="Drag or use ↑ and ↓ to resize. Double-click to reset."
      onDoubleClick={() => resize(0)}
      onPointerDown={e => {
        if (e.button !== 0 || !e.isPrimary) return
        e.currentTarget.setPointerCapture(e.pointerId)
        drag.current = { y: e.clientY, rows }
      }}
      onLostPointerCapture={() => { drag.current = undefined }}
      onPointerMove={e => {
        if (drag.current && e.currentTarget.hasPointerCapture(e.pointerId)) {
          const n = drag.current.rows + Math.round((drag.current.y - e.clientY) / rowStep)
          if (n !== rows) resize(Math.max(1, n))
        }
      }}
      onKeyDown={e => {
        const next: Record<string, number> = { ArrowUp: rows + 1, ArrowDown: Math.max(1, rows - 1), Home: 1, End: limit }
        if (Object.hasOwn(next, e.key)) { e.preventDefault(); resize(next[e.key]) }
      }}
    />}
    <div className="fx-tools">
      <strong>3D FX</strong>
      <label>
        <svg width="16" height="16" viewBox="0 0 20 20" stroke="currentColor" strokeWidth="1.6" fill="none" aria-hidden>
          <circle cx="8" cy="8" r="6"/><path d="M12.5 12.5L18 18"/>
        </svg>
        <input type="search" placeholder="Find a mode or parameter…" aria-label="Search all effects"
          value={query} onChange={e => setQuery(e.target.value)} />
      </label>
      <small role="status">{hits.length} / {effects.length}</small><b>A–Z</b>
      <button onClick={() => setBanks(!banks)}>{banks ? 'List' : 'Banks'}</button>
      <button onClick={() => {
        setFilter(query); setCategory('All')
        library.current?.showModal()
        library.current?.querySelector('input')?.focus()
      }}><span>Mode </span>library ↗</button>
      {banks ? <>
        <button aria-label="Previous bank" disabled={pages === 1} onClick={() => setBank((page + pages - 1) % pages)}>‹</button>
        <span>{page + 1}/{pages}</span>
        <button aria-label="Next bank" disabled={pages === 1} onClick={() => setBank((page + 1) % pages)}>›</button>
      </> : <button aria-controls="fx-list" aria-expanded={full} disabled={limit <= 1}
        onClick={() => full ? expanded ? setExpanded(false) : resize(1) : setExpanded(true)}>
        {full ? '↓ ' : '↑ '}<span>{full ? expanded ? 'Restore' : 'Collapse' : 'Expand'}</span>
      </button>}
    </div>
    <div id="fx-list" className={banks ? 'fx-banks' : 'fx-list'} ref={list}
      style={banks ? undefined : { height: rows * rowStep - 4 }}>
      {visible.map(e => tile(e))}
      {!visible.length && <p>{effects.length ? 'No matches. Try “Field” or “speed”.' : 'Waiting for modes…'}</p>}
    </div>

    <dialog ref={library} className="fx-library" aria-label="Mode library" onKeyDown={e => e.stopPropagation()}>
      <div className="fx-tools">
        <strong>Mode library</strong>
        <button aria-pressed={!gallery} onClick={() => setGallery(false)}>List</button>
        <button aria-pressed={gallery} onClick={() => setGallery(true)}>Gallery</button>
        <button aria-label="Close library" onClick={() => library.current?.close()}>✕</button>
      </div>
      <div className="fx-tools">
        <label><input type="search" aria-label="Search mode library" placeholder="Name or parameter…"
          value={filter} onChange={e => setFilter(e.target.value)} /></label>
        <select aria-label="Mode category" value={category} onChange={e => setCategory(e.target.value)}>
          {['All', 'Scene', 'Custom', 'Built-in', 'Field'].map(c => <option key={c}>{c}</option>)}
        </select>
        <small role="status">{results.length} / {effects.length}</small>
      </div>
      <div className={gallery ? 'fx-gallery' : 'fx-results'} key={category + filter}>
        {results.map(e => <div key={e.id}>
          {tile(e, !gallery)}
          {(e.scope === 'scene' || e.scope === 'custom') && <div className="fx-actions">
            {onEdit && <button onClick={() => { library.current?.close(); onEdit(e.id) }}>Edit</button>}
            {onCopy && <button onClick={() => onCopy(e.id)}>Copy</button>}
            <a href={'/api/effects/custom/' + encodeURIComponent(e.id) + '/source?download=true'} download>↓ .py</a>
          </div>}
        </div>)}
        {!results.length && <p>No matches. Try a different name or category.</p>}
      </div>
    </dialog>
  </section>
}
