"""Core Pydantic models for controllers, cameras, scan rounds, and 3D maps."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class WLEDController(BaseModel):
    id: str  # e.g. "wled-f2d05c" or IP
    name: str
    ip: str
    led_count: int
    version: str = ""
    arch: str = "esp32"
    online: bool = True
    selected: bool = True
    mac: str = ""
    bridge_only: bool = False  # Temporary movable tie-point prop: scoped per-round during solve, excluded from fused map & FX
    max_pin_leds: int = 0  # Longest single WS2812B GPIO bus length (from /json/cfg hw.led.ins); 0 = fallback to led_count
    bus_lengths: list[int] = Field(default_factory=list)  # Ordered per-GPIO pin LED counts (from /json/cfg hw.led.ins)


class CameraIntrinsics(BaseModel):
    fx: float
    fy: float
    cx: float
    cy: float
    dist: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    source: str = "estimated_fov"


class CameraNode(BaseModel):
    id: str
    name: str
    model: str = ""
    platform: Literal["macos", "android", "ios", "web", "http"] = "android"
    transport: Literal["local", "wifi", "usb_adb", "browser", "manual"] = "wifi"
    base_url: str
    device_param: str | None = None
    width: int = 1920
    height: int = 1080
    hardware_level: str = ""
    battery: int = -1
    online: bool = True
    enabled: bool = True
    supports_manual_exposure: bool = False
    supports_manual_focus: bool = False
    config_locked_by_other_app: bool = False
    ev_min: int = -12
    ev_max: int = 12
    exposure_min_ns: int = 100_000
    exposure_max_ns: int = 100_000_000
    iso_min: int = 50
    iso_max: int = 3200
    current_config: dict[str, Any] = Field(default_factory=dict)
    intrinsics: CameraIntrinsics | None = None
    gravity_cam: list[float] | None = None  # Unit gravity (down) vector in OpenCV camera coords
    last_seen: float = 0.0


class Candidate2D(BaseModel):
    u: float
    v: float
    score: float
    snr: float = 0.0
    hamming_dist: int = 0
    margin: float = 0.0
    psf_sigma: float = 1.5
    peak_intensity: float = 0.0


class ViewObservations(BaseModel):
    view_id: str  # "{round_id}:{camera_id}"
    round_id: str
    camera_id: str
    camera_name: str
    width: int
    height: int
    intrinsics: CameraIntrinsics
    # global_led_id (int as str in JSON) -> list of Candidate2D hypotheses (best first)
    detections: dict[int, list[Candidate2D]] = Field(default_factory=dict)
    color_matrix: list[list[float]] | None = None
    gravity_cam: list[float] | None = None
    timestamp: float = 0.0


class ScanRound(BaseModel):
    round_id: str
    label: str = ""
    mode: Literal["ternary_ecc", "patch_update", "delta_ternary", "sequential"] = "ternary_ecc"
    created_at: float
    duration_sec: float = 0.0
    enabled: bool = True
    views: list[ViewObservations] = Field(default_factory=list)


class LEDDescriptor(BaseModel):
    global_id: int
    controller_id: str
    controller_name: str
    led_index: int


class MappedLED3D(BaseModel):
    global_id: int
    controller_id: str
    controller_name: str
    led_index: int
    x: float
    y: float
    z: float
    source: Literal["measured", "interpolated", "unmapped"] = "measured"
    views_count: int = 0
    reproj_error_px: float = 0.0
    confidence: float = 1.0
    component_id: int = 0
    uncertainty: float = 0.0


class SolvedCameraPose(BaseModel):
    view_id: str
    round_id: str
    camera_id: str
    camera_name: str
    rvec: list[float]  # Rodrigues 3-vector (world -> cam)
    tvec: list[float]  # 3-vector (world -> cam)
    position: list[float]  # 3D camera center in world coordinates
    look_dir: list[float]  # Unit forward vector in world coordinates
    up_dir: list[float]  # Unit up vector in world coordinates
    component_id: int = 0
    inlier_count: int = 0
    median_reproj_px: float = 0.0


class ComponentSummary(BaseModel):
    component_id: int
    view_ids: list[str]
    led_count: int
    median_reproj_px: float = 0.0


class Map3DResult(BaseModel):
    leds: list[MappedLED3D] = Field(default_factory=list)
    cameras: list[SolvedCameraPose] = Field(default_factory=list)
    components: list[ComponentSummary] = Field(default_factory=list)
    total_leds: int = 0
    measured_count: int = 0
    interpolated_count: int = 0
    single_view_count: int = 0
    unmapped_count: int = 0
    bridge_led_count: int = 0
    median_reproj_px: float = 0.0
    solve_time_sec: float = 0.0
    scale_meters_per_unit: float = 1.0
    rotation_euler_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class SceneEffectSettings(BaseModel):
    effect_id: str = "sweep_plane"
    fps: float = 60.0
    brightness: float = 0.75
    params: dict[str, Any] = Field(default_factory=dict)
    sync_fps: bool = True
    sync_latch: bool = True
    running: bool = False


class StudioSettings(BaseModel):
    active_project: str = "default"
    color_mode: Literal["live", "coverage", "controller"] = "live"
    show_cameras: bool = True
    show_pip: bool = True
    auto_pause_pip: bool = True
    scan_mode: Literal["ternary_ecc", "patch_update", "delta_ternary", "sequential"] = "ternary_ecc"
    scan_brightness: int = 140
    scan_settle_ms: int = 110
    walk_interval_sec: int = 8
    diffused_recovery: bool = False
    last_online_wled_macs: list[str] = Field(default_factory=list)


class PlaneCorridor(BaseModel):
    normal: list[float] = Field(default_factory=lambda: [0.0, -1.0, 0.0])  # Unit vector: Plane A (Start) -> Plane B (End)
    d_start: float = -0.35
    d_end: float = 0.25
    clip_outside: bool = True
    feather: float = 0.06
    controller_ids: list[str] = Field(default_factory=list)


class PlanePreset(BaseModel):
    id: str
    name: str
    corridor: PlaneCorridor = Field(default_factory=PlaneCorridor)
    animation: Literal[
        "icy_shooting_stars",
        "matrix_rain",
        "fire_embers",
        "prism_comets",
        "laser_pulse",
        "aurora_curtain",
    ] = "icy_shooting_stars"
    params: dict[str, Any] = Field(default_factory=dict)


class GroupShape(BaseModel):
    """Optional 3D geometry volume attached to an LEDGroup (box, extruded polygon prism, or sphere)."""

    kind: Literal["box", "prism", "sphere"] = "box"
    center: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    size: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5])
    yaw_deg: float = 0.0
    radius: float = 0.35
    polygon_xz: list[list[float]] = Field(default_factory=list)
    y_min: float = -0.5
    y_max: float = 0.5


class LEDGroup(BaseModel):
    """Named painted/boxed/shaped 3D LED zone with its own isolated parallel planes & animation."""

    id: str
    name: str
    color: str = "#38bdf8"
    enabled: bool = True
    led_ids: list[int] = Field(default_factory=list)
    shape: GroupShape | None = None
    corridor: PlaneCorridor = Field(default_factory=PlaneCorridor)
    animation: str = "icy_shooting_stars"
    brightness: float = 1.0
    params: dict[str, Any] = Field(
        default_factory=lambda: {
            "speed": 1.0,
            "density": 0.65,
            "tail": 0.36,
            "sparkle": 0.35,
            "ambient": 0.0,
        }
    )


class ProjectData(BaseModel):
    name: str
    created_at: float
    locked: bool = False
    controllers: list[WLEDController] = Field(default_factory=list)
    led_table: list[LEDDescriptor] = Field(default_factory=list)
    rounds: list[ScanRound] = Field(default_factory=list)
    map_3d: Map3DResult | None = None
    effect_settings: SceneEffectSettings | None = None
    valid_from_round: dict[int, int] = Field(default_factory=dict)
    patch_start_round: int = 0
    plane_presets: list[PlanePreset] = Field(default_factory=list)
    led_groups: list[LEDGroup] = Field(default_factory=list)
