const paths = {
  stop: 'M5 5h14v14H5z',
  step: 'M5 5l10 7-10 7zM19 5v14',
  studio: 'M3 4h18v16H3zM8 4v16m8-16v16M8 16h8',
  console: 'M5 3v11m0 4v3M12 3v4m0 4v10M19 3v8m0 4v6M2 14h6v4H2zM9 7h6v4H9zM16 11h6v4h-6z',
  immersion: 'M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5M5 12q7-9 14 0-7 9-14 0M12 11v2',
  panel: 'M3 4h18v16H3zM15 4v16',
  speaker: 'M3 9h4l5-4v14l-5-4H3zM16 9q3 3 0 6M19 6q6 6 0 12',
  silent: 'M3 9h4l5-4v14l-5-4H3zM16 10l5 5m-5 0 5-5',
  more: 'M5 12h.5m6.25 0h.5m6.25 0h.5',
  layers: 'm2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',
  scan: 'M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5M2 12h20M7 8h10M7 16h10',
  cam: 'M2 6h13v12H2zM15 10l7-4v12l-7-4z',
  field: 'M9 12a3 3 0 1 1 6 0 3 3 0 1 1-6 0M6 6q-6 6 0 12m12-12q6 6 0 12M3 3q-7 9 0 18M21 3q7 9 0 18',
  audio: 'M2 10v4m4-9v14m4-17v20m4-15v10m4-12v14m4-9v4',
  chip: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M2 9h3m-3 6h3m4 4v3m6-3v3m4-13h3m-3 6h3',
  desktop: 'M2 4h20v13H2zM12 17v4m-5 0h10',
  phone: 'M6 2h12v20H6zM11 19h2',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  down: 'm6 9 6 6 6-6',
  x: 'M6 6l12 12M6 18 18 6',
  plus: 'M12 5v14M5 12h14',
  eye: 'M2 12q10-15 20 0-10 15-20 0M9 12a3 3 0 1 1 6 0 3 3 0 1 1-6 0',
  mute: 'M3 3l18 18M9 5q7-2 13 7l-3 4m-4 3Q7 20 2 12l3-4',
  reset: 'M4 10a8 8 0 1 1 2 8M4 4v6h6',
  pause: 'M7 5h3v14H7zm7 0h3v14h-3z',
  play: 'M6 4l13 8-13 8z',
  search: 'M3 10a7 7 0 1 1 14 0 7 7 0 1 1-14 0M15 15l6 6',
  expand: 'M3 9V3h6M15 3h6v6M3 15v6h6m6 0h6v-6',
  lock: 'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3',
}

export function Icon({ name, size = 16 }: { name: keyof typeof paths; size?: number }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true"
    fill={['play', 'pause', 'stop'].includes(name) ? 'currentColor' : 'none'}
    stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
  </svg>
}
