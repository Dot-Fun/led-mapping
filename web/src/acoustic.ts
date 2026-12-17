export interface AcousticMic {
  id: string
  name: string
  x: number | null
  z: number | null
  radius: number
  component: number | null
  position: 'manual' | 'measured' | 'estimated' | 'missing'
  activity: number
  online: boolean
  muted: boolean
  sensitivity: number
  spread: number
  level: number
  background: number
  bands: number[]
  pps: number
  age_ms: number | null
  learning: number
}
export type FieldMode = 'inspect' | 'place' | 'simulate' | 'walk'
export interface AcousticOverlayProps {
  mics: AcousticMic[]
  selected: string | null
  mode: FieldMode
  marks: {x:number,z:number,result:'heard'|'weak'|'missed'}[]
  onSelect: (id:string) => void
  onPoint: (x:number,z:number) => void
}
export interface FieldState {
  project: string
  excluded: {id:string,name:string}[]
  simulation: boolean
  settings: {
    enabled: boolean
    port: number
    sensitivity: number
    suppression: number
    spread: number
    strength: number
    release: number
  }
  mics: AcousticMic[]
  marks: (AcousticOverlayProps['marks'][number] & {kind: string, peaks: Record<string,number>})[]
  solo: string | null
  error: string
}
