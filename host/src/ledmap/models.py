"""Core Pydantic models for controllers, cameras, scan rounds, and 3D maps."""
from __future__ import annotations

from typing import Annotated, Any, Literal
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
    master_speed: float = Field(default=1.0, ge=0.1, le=3.0)
    params: dict[str, Any] = Field(default_factory=dict)
    sync_fps: bool = True
    sync_latch: bool = True
    mode_fade: bool = True
    running: bool = False


class SpeakerSync(BaseModel):
    measured_ms: float | None = None
    calibrated_at: str | None = None
    trim_ms: int = Field(default=0, ge=-500, le=500)


class StudioSettings(BaseModel):
    audio_enabled: bool = False
    audio_strength: float = Field(default=0.5, ge=0, le=1)
    audio_sensitivity: float = Field(default=0.5, ge=0, le=1)
    audio_pulse: float = Field(default=1, ge=0, le=2)
    audio_flow: float = Field(default=1, ge=0, le=2)
    audio_shimmer: float = Field(default=1, ge=0, le=2)
    audio_speakers: dict[str, SpeakerSync] = Field(default_factory=dict)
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
    simulation_mode: bool = False
    last_online_wled_macs: list[str] = Field(default_factory=list)
    forgotten_wled: list[str] = Field(default_factory=list)  # controllers the user deleted from Studio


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


AcousticCoordinate = Annotated[float, Field(ge=-1e9, le=1e9)]
AcousticPoint = tuple[AcousticCoordinate, AcousticCoordinate]


class Microphone(BaseModel, extra="forbid", allow_inf_nan=False):
    installed: bool = True
    muted: bool = False
    sensitivity: float = Field(default=1, ge=0, le=2)
    spread: float = Field(default=1, ge=0.25, le=3)
    point: AcousticPoint | None = None
    frame: str = ""


class AcousticSettings(BaseModel, extra="forbid", allow_inf_nan=False):
    enabled: bool = False
    port: int = Field(default=11988, ge=1024, le=65535)
    sensitivity: float = Field(default=0.5, ge=0, le=1)
    suppression: float = Field(default=0.65, ge=0, le=1)
    spread: float = Field(default=1, ge=0.25, le=3)
    strength: float = Field(default=0.8, ge=0, le=1)
    release: float = Field(default=4, ge=0.25, le=15)
    microphones: dict[str, Microphone] = Field(default_factory=dict, max_length=64)


class ProjectData(BaseModel):
    acoustic: AcousticSettings = Field(default_factory=AcousticSettings)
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


def led_table_capacity(led_table: list[LEDDescriptor]) -> int:
    """Return the required flat RGB/XYZ buffer length (max global_id + 1, or 0 if empty).

    Always use this instead of len(led_table) when indexing buffers by LEDDescriptor.global_id
    so sparse or filtered led_tables can never truncate trailing controllers.
    """
    if not led_table:
        return 0
    return max((int(d.global_id) for d in led_table), default=-1) + 1


def validate_project_integrity(
    project: ProjectData,
    *,
    active_controllers: list[WLEDController] | None = None,
    engine_rgb_len: int | None = None,
) -> list[str]:
    """Fast, venue-agnostic invariant check for global_id / led_table / map_3d / engine alignment."""
    warnings: list[str] = []
    table = project.led_table
    seen_gids: set[int] = set()
    dup_gids = 0
    ctrl_by_id = {c.id: c for c in project.controllers}
    active_by_id = {c.id: c for c in (active_controllers if active_controllers is not None else project.controllers)}
    oob_led_index_ctrls: set[str] = set()

    for d in table:
        if d.global_id < 0 or d.global_id in seen_gids:
            dup_gids += 1
        else:
            seen_gids.add(d.global_id)
        c = active_by_id.get(d.controller_id) or ctrl_by_id.get(d.controller_id)
        if c is not None and c.led_count > 0 and not (0 <= d.led_index < c.led_count):
            oob_led_index_ctrls.add(c.name or c.id)

    if dup_gids > 0:
        warnings.append(f"led_table has {dup_gids} duplicate or negative global_id entries")
    for cname in sorted(oob_led_index_ctrls):
        warnings.append(f"Controller '{cname}' has led_table indices outside its led_count")

    if project.map_3d is not None:
        orphan_map = 0
        truncated_active: dict[str, int] = {}
        for led in project.map_3d.leds:
            if led.source not in ("measured", "interpolated"):
                continue
            if seen_gids and led.global_id not in seen_gids:
                orphan_map += 1
            if (
                engine_rgb_len is not None
                and led.controller_id in active_by_id
                and led.global_id >= engine_rgb_len
            ):
                truncated_active[led.controller_name or led.controller_id] = (
                    truncated_active.get(led.controller_name or led.controller_id, 0) + 1
                )
        if orphan_map > 0:
            warnings.append(f"map_3d has {orphan_map} mapped LEDs whose global_id is absent from led_table")
        for cname, cnt in sorted(truncated_active.items()):
            warnings.append(
                f"Active controller '{cname}' has {cnt} mapped LEDs beyond engine RGB length ({engine_rgb_len})"
            )

    return warnings
