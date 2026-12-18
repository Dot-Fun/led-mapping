export interface WLEDController {
  id: string
  name: string
  ip: string
  led_count: number
  bus_lengths?: number[]
  version: string
  arch: string
  online: boolean
  selected: boolean
  bridge_only?: boolean
}

export interface WLEDDiagnostics {
  id: string
  name: string
  ip: string
  led_count: number
  version: string
  reachable: boolean
  optimized: boolean
  issues: string[]
  live?: boolean
  live_mode?: string
  live_fps?: number
  rssi?: number
  signal?: number
  max_pin_leds?: number
  hw_max_fps?: number
  fps_cap?: number
  wifi_sleep?: boolean
  no_gc?: boolean
}

export interface CameraNode {
  id: string
  name: string
  model: string
  platform: 'macos' | 'android' | 'ios' | 'web' | 'http'
  transport: 'local' | 'wifi' | 'usb_adb' | 'browser' | 'manual'
  base_url: string
  width: number
  height: number
  hardware_level: string
  battery: number
  online: boolean
  enabled: boolean
  supports_manual_exposure: boolean
  supports_manual_focus: boolean
  config_locked_by_other_app: boolean
  ev_min: number
  ev_max: number
  current_config: Record<string, unknown>
  intrinsics?: {
    fx: number
    fy: number
    cx: number
    cy: number
    source: string
  }
}

export interface MappedLED3D {
  global_id: number
  controller_id: string
  controller_name: string
  led_index: number
  x: number
  y: number
  z: number
  source: 'measured' | 'interpolated' | 'unmapped'
  views_count: number
  reproj_error_px: number
  confidence: number
  component_id: number
  uncertainty: number
}

export interface SolvedCameraPose {
  view_id: string
  round_id: string
  camera_id: string
  camera_name: string
  position: [number, number, number]
  look_dir: [number, number, number]
  up_dir: [number, number, number]
  component_id: number
  inlier_count: number
  median_reproj_px: number
}

export interface ComponentSummary {
  component_id: number
  view_ids: string[]
  led_count: number
  median_reproj_px: number
}

export interface Map3DResult {
  leds: MappedLED3D[]
  cameras: SolvedCameraPose[]
  components: ComponentSummary[]
  total_leds: number
  measured_count: number
  interpolated_count: number
  single_view_count: number
  unmapped_count: number
  bridge_led_count?: number
  median_reproj_px: number
  solve_time_sec: number
  scale_meters_per_unit: number
  rotation_euler_deg: [number, number, number]
}

export interface ScanRound {
  round_id: string
  label: string
  mode: string
  created_at: number
  duration_sec: number
  enabled: boolean
  views: Array<{
    view_id: string
    camera_id: string
    camera_name: string
    detection_count?: number
    detections?: Record<string, unknown[]>
  }>
}

export interface PlaneCorridor {
  normal: [number, number, number]
  d_start: number
  d_end: number
  clip_outside: boolean
  feather: number
  controller_ids: string[]
}

export interface PlanePreset {
  id: string
  name: string
  corridor: PlaneCorridor
  animation: string
  params: Record<string, unknown>
}

export interface GroupShape {
  kind: 'box' | 'prism' | 'sphere'
  center: [number, number, number]
  size: [number, number, number]
  yaw_deg: number
  radius: number
  polygon_xz: [number, number][]
  y_min: number
  y_max: number
}

export interface LEDGroup {
  id: string
  name: string
  color: string
  enabled: boolean
  led_ids: number[]
  shape?: GroupShape | null
  corridor: PlaneCorridor
  animation: string
  brightness: number
  params: Record<string, unknown>
}

export interface ProjectData {
  name: string
  locked?: boolean
  controllers: WLEDController[]
  rounds: ScanRound[]
  map_3d: Map3DResult | null
  plane_presets?: PlanePreset[]
  led_groups?: LEDGroup[]
}

export interface EffectMeta {
  id: string
  name: string
  description: string
  defaults: Record<string, unknown>
  scope?: 'scene' | 'custom' | 'builtin'
  source_filename?: string
  source_path?: string
}

export interface ProjectSummary {
  name: string
  dir_name?: string
  locked?: boolean
  rounds: number
  total_leds: number
  measured_count: number
  interpolated_count?: number
  median_reproj_px?: number
  created_at: number
}

export interface StudioSettings {
  audio_enabled?: boolean
  audio_strength?: number
  audio_sensitivity?: number
  audio_pulse?: number
  audio_flow?: number
  audio_shimmer?: number
  active_project: string
  color_mode: 'live' | 'coverage' | 'controller'
  show_cameras: boolean
  show_pip: boolean
  auto_pause_pip: boolean
  scan_mode: 'ternary_ecc' | 'patch_update' | 'delta_ternary' | 'sequential'
  scan_brightness: number
  scan_settle_ms: number
  walk_interval_sec: number
  diffused_recovery?: boolean
  simulation_mode?: boolean
}

export interface PinTrimBusReport {
  bus_index: number
  pin: number[] | number | null
  start: number
  current_len: number
  mapped_count: number
  last_dense_rel: number
  suggested_len: number
  savings: number
  current_wire_fps?: number
  suggested_wire_fps?: number
}

export interface PinTrimControllerReport {
  controller_id: string
  name: string
  ip: string
  arch?: string
  version?: string
  reachable: boolean
  can_trim: boolean
  current_total?: number
  suggested_total?: number
  ghost_leds?: number
  current_pkts?: number
  suggested_pkts?: number
  current_hw_max_fps?: number
  suggested_hw_max_fps?: number
  buses?: PinTrimBusReport[]
  error?: string
}

export interface PinTrimPreview {
  controllers: PinTrimControllerReport[]
  total_ghost_leds: number
  current_total_pkts: number
  suggested_total_pkts: number
}

export interface EffectState {
  running: boolean
  effect_id: string
  fps: number
  effective_fps?: number
  recommended_fps?: number
  sync_fps?: boolean
  sync_latch?: boolean
  mode_fade?: boolean
  bottleneck_controller?: string
  max_bus_latch_ms?: number
  brightness: number
  master_speed?: number
  params: Record<string, unknown>
  actual_fps?: number
  render_ms?: number
  jitter_ms?: number
  frames_sent?: number
  simulation_mode?: boolean
  paused?: boolean
  phase_t?: number
  effect_errors?: Record<string, string>
}
