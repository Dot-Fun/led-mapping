"""Built-in vectorized NumPy 3D spatial effects (<1 ms per frame for 2,000+ LEDs)."""
from __future__ import annotations

import importlib.util
import inspect
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

EffectFn = Callable[..., np.ndarray]


@dataclass
class EffectContext:
    """Spatial + hardware context passed to 4-arg custom shaders: render(xyz, t, params, ctx)."""

    scene_name: str = ""
    xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    controller_ids: list[str] = field(default_factory=list)
    controller_names: list[str] = field(default_factory=list)
    led_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    global_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    bus_lengths: dict[str, list[int]] = field(default_factory=dict)
    masks_by_name: dict[str, np.ndarray] = field(default_factory=dict)
    masks_by_id: dict[str, np.ndarray] = field(default_factory=dict)
    groups: list[dict[str, Any]] = field(default_factory=list)
    available_effects: dict[str, dict[str, Any]] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    dt: float = 0.033
    audio_weights: np.ndarray | None = None


def _hsv_to_rgb_f32(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized HSV [0,1] -> RGB float32 [0.0, 255.0] (N, 3)."""
    h = np.mod(h, 1.0)
    i = np.floor(h * 6.0).astype(np.int32)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i_mod = i % 6

    r = np.select([i_mod == 0, i_mod == 1, i_mod == 2, i_mod == 3, i_mod == 4, i_mod == 5], [v, q, p, p, t, v])
    g = np.select([i_mod == 0, i_mod == 1, i_mod == 2, i_mod == 3, i_mod == 4, i_mod == 5], [t, v, v, q, p, p])
    b = np.select([i_mod == 0, i_mod == 1, i_mod == 2, i_mod == 3, i_mod == 4, i_mod == 5], [p, p, t, v, v, q])
    rgb = np.stack([r, g, b], axis=1).astype(np.float32, copy=False)
    return np.clip(rgb * np.float32(255.0), 0.0, 255.0)


def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized HSV [0,1] -> RGB uint8 (N, 3)."""
    return np.rint(_hsv_to_rgb_f32(h, s, v)).astype(np.uint8)


def _finalize_rgb(rgb_f32: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Return float32 [0..255] when the real-time dither pipeline requests it, else uint8."""
    if params.get("_float32"):
        return np.clip(rgb_f32.astype(np.float32, copy=False), 0.0, 255.0)
    return np.clip(np.rint(rgb_f32), 0.0, 255.0).astype(np.uint8)


def _normalize_bbox(xyz: np.ndarray) -> np.ndarray:
    """Normalize arbitrary 3D coordinates into [-1, 1] isotropic cube for scale-invariant effects."""
    if len(xyz) == 0:
        return xyz
    lo = np.min(xyz, axis=0)
    hi = np.max(xyz, axis=0)
    center = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
    if span < 1e-6:
        return np.zeros_like(xyz)
    return (xyz - center) / (0.5 * span)


def effect_sweep_plane(xyz: np.ndarray, t: float, params: dict[str, Any]) -> np.ndarray:
    """Glowing 3D plane sweeping back and forth along X, Y, Z, or diagonal axis."""
    p = _normalize_bbox(xyz)
    speed = float(params.get("speed", 0.7))
    thickness = float(params.get("thickness", 0.25))
    if audio := params.get("_audio"):
        thickness *= 1.0 + 0.18 * audio[0]
    axis = str(params.get("axis", "y")).lower()
    hue_shift = float(params.get("hue", 0.55))

    if axis == "x":
        coord = p[:, 0]
    elif axis == "z":
        coord = p[:, 2]
    elif axis == "diag":
        coord = (p[:, 0] + p[:, 1] + p[:, 2]) / 1.732
    else:
        coord = p[:, 1]

    pos = np.sin(t * speed * np.pi)
    if music := params.get("_music"):
        thickness *= 1 + 0.55 * music[0]
        pos = pos + 0.22 * music[1] * np.sin(3 * p[:, 0] + 2 * p[:, 2])
        echo = params.get("_music_tail", (0.,))[0]
        pos += 0.10 * (music[0] - echo) * p[:, 0] + 0.04 * music[2] * np.sin(6 * p[:, 2])
    dist = np.abs(coord - pos)
    val = np.exp(-((dist / max(thickness, 0.03)) ** 2))
    hue = (hue_shift + 0.25 * (coord + 1.0) * 0.5 + t * 0.05) % 1.0
    sat = np.full(len(p), 0.85, dtype=np.float32)
    return _finalize_rgb(_hsv_to_rgb_f32(hue, sat, val), params)


def effect_expanding_sphere(xyz: np.ndarray, t: float, params: dict[str, Any]) -> np.ndarray:
    """3D spherical shockwaves radiating from a movable 3D center."""
    p = _normalize_bbox(xyz)
    speed = float(params.get("speed", 1.1))
    freq = float(params.get("scale", 2.5))
    ox = float(params.get("origin_x", 0.0))
    oy = float(params.get("origin_y", 0.0))
    oz = float(params.get("origin_z", 0.0))

    r = np.linalg.norm(p - np.array([ox, oy, oz], dtype=np.float32), axis=1)
    if music := params.get("_music"):
        echo = params.get("_music_tail", (0.,))[0]
        # The near shells lift first, then the outer shells follow.
        front = music[0] + (echo - music[0]) * np.clip(r * 0.6, 0., 1.)
        r -= 0.14 * front + 0.09 * music[1] * p[:, 1] + 0.03 * music[2] * np.sin(5 * r)
    wave = 0.5 + 0.5 * np.sin(r * freq * np.pi - t * speed * 2.0 * np.pi)
    bass = params.get("_audio", (0.0, 0.0, 0.0))[0]
    val = wave ** (2.2 - 0.35 * bass)
    hue = (r * 0.35 - t * speed * 0.2) % 1.0
    sat = np.full(len(p), 0.92, dtype=np.float32)
    return _finalize_rgb(_hsv_to_rgb_f32(hue, sat, val), params)


def effect_plasma_3d(xyz: np.ndarray, t: float, params: dict[str, Any]) -> np.ndarray:
    """Smooth volumetric 3D plasma field across all LEDs."""
    p = _normalize_bbox(xyz)
    speed = float(params.get("speed", 0.8))
    scale = float(params.get("scale", 2.4))
    tt = t * speed

    if music := params.get("_music"):
        # Bend adjacent layers in opposite directions.
        p[:, 0] += 0.46 * music[1] * np.sin(p[:, 1] * 2.5 + tt)
        p[:, 2] += 0.32 * music[0] * np.cos(p[:, 0] * 3 - tt)
        echo = params.get("_music_tail", (0.,))[0]
        p[:, 1] += 0.16 * echo * np.sin(p[:, 2] * 3 + tt) + 0.08 * music[2] * np.cos(6 * p[:, 0])

    v1 = np.sin(p[:, 0] * scale + tt)
    v2 = np.sin(p[:, 1] * scale * 1.1 - tt * 1.3)
    v3 = np.sin(p[:, 2] * scale * 0.9 + tt * 0.7)
    v4 = np.sin(np.linalg.norm(p, axis=1) * scale * 1.2 - tt * 1.1)
    field = (v1 + v2 + v3 + v4) * 0.25  # [-1, 1]
    if audio := params.get("_audio"):
        field += (v1 - v3) * (0.035 * audio[1])

    hue = (0.5 + 0.5 * field + tt * 0.06) % 1.0
    sat = np.full(len(p), 0.9, dtype=np.float32)
    val = np.clip(0.35 + 0.65 * (0.5 + 0.5 * np.cos(field * np.pi)), 0.0, 1.0)
    return _finalize_rgb(_hsv_to_rgb_f32(hue, sat, val), params)


def effect_helix_vortex(xyz: np.ndarray, t: float, params: dict[str, Any]) -> np.ndarray:
    """3D cylindrical rainbow spiral rotating around the vertical Y axis."""
    p = _normalize_bbox(xyz)
    speed = float(params.get("speed", 1.0))
    twist = float(params.get("scale", 2.0))
    if audio := params.get("_audio"):
        twist += 0.08 * audio[1]
    reverse = bool(params.get("reverse", True))
    direction = 1.0 if reverse else -1.0
    angle = np.arctan2(p[:, 2], p[:, 0]) / (2.0 * np.pi)
    if music := params.get("_music"):
        echo = params.get("_music_tail", (0.,))[0]
        turn = music[0] + (echo - music[0]) * (0.5 + 0.5 * p[:, 1])
        angle += direction * (0.11 * turn + 0.13 * music[1] * p[:, 1] + 0.035 * music[2] * np.sin(6 * p[:, 1]))
    hue = (angle + p[:, 1] * 0.35 * twist + direction * t * speed * 0.35) % 1.0
    sat = np.full(len(p), 0.95, dtype=np.float32)
    val = np.full(len(p), 0.95, dtype=np.float32)
    return _finalize_rgb(_hsv_to_rgb_f32(hue, sat, val), params)


def effect_rising_embers(xyz: np.ndarray, t: float, params: dict[str, Any]) -> np.ndarray:
    """Volumetric 3D fire & rising sparks moving upward along +Y."""
    p = _normalize_bbox(xyz)
    speed = float(params.get("speed", 1.2))
    scale = float(params.get("scale", 3.0))

    y_flow = p[:, 1] - t * speed * 0.9
    if music := params.get("_music"):
        y_flow -= 0.11 * music[0] + 0.08 * music[2] * np.sin(4 * p[:, 0])
        echo = params.get("_music_tail", (0.,))[0]
        p[:, 0] += (0.06 * echo + 0.12 * music[1]) * np.sin(2 * y_flow)
    turbulence = (
        np.sin(p[:, 0] * scale * 1.7 + y_flow * scale * 2.2)
        * np.cos(p[:, 2] * scale * 1.5 - t * speed * 1.4)
        + 0.5 * np.sin(y_flow * scale * 4.0 + p[:, 0] * 3.0)
    )
    height_fade = np.clip(1.0 - 0.45 * (p[:, 1] + 1.0), 0.15, 1.0)
    if audio := params.get("_audio"):
        height_fade += (1.0 - height_fade) * (0.12 * audio[0])
    heat = np.clip((0.55 + 0.45 * turbulence) * height_fade, 0.0, 1.0)

    # Fire palette: black -> deep red -> orange -> bright yellow-white
    r = np.clip(heat * 2.2, 0.0, 1.0)
    g = np.clip((heat - 0.35) * 1.9, 0.0, 1.0)
    b = np.clip((heat - 0.78) * 3.5, 0.0, 1.0)
    return _finalize_rgb(np.stack([r, g, b], axis=1).astype(np.float32) * np.float32(255.0), params)


def effect_living_forest(xyz: np.ndarray, t: float, params: dict[str, Any]) -> np.ndarray:
    """Slow waves of jade foliage opening to amber near an active microphone."""
    x, y, z = _normalize_bbox(xyz).T
    t *= float(params.get("speed", 1.0))
    beat, swell, air = params.get("_music", (0., 0., 0.))
    idle = np.clip(float(params.get("idle_brightness", 0.12)), 0., 1.)
    canopy = 0.5 + 0.5 * np.sin(2.3 * x + 1.6 * z + 0.68 * t + swell + np.cos(3 * y - t * 0.42))
    leaves = 0.5 + 0.5 * np.cos(8 * x - 5 * z + 2 * y - t * 1.25 + air)
    green = idle * (0.45 + 0.55 * canopy)
    amber = params.get("_activity", 0.) * (0.68 + 0.26 * leaves + 0.06 * beat)
    rgb = np.column_stack((0.09 * green + amber, green + 0.61 * amber, green * (0.6 - 0.4 * canopy) + 0.14 * amber))
    return _finalize_rgb(255 * rgb, params)


def effect_echoes(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: EffectContext | None = None) -> np.ndarray:
    """Send a luminous front from strong to weak contours of each active region."""
    t *= float(params.get("speed", 1.0))
    beat, swell, air = params.get("_music", (0., 0., 0.))
    activity = params.get("_activity")
    tide = 0.065 + 0.03 * np.sin(3 * _normalize_bbox(xyz)[:, 2] - t + swell)
    wave = np.zeros_like(tide)
    if activity is not None:
        # Local clocks let two sounds launch independent ripples without inventing a midpoint.
        state = ctx.state if ctx is not None else {}
        if ctx is not None and not np.array_equal(state.get("echo_ids"), ctx.global_ids):
            state["echo_ids"] = ctx.global_ids
            state["echo_start"] = np.full(len(xyz), t)
            state["echo_level"] = 0.
        previous = state.get("echo_level", 0.)
        trigger = ((previous < 0.025) & (activity >= 0.025)) | (activity - previous > 0.25)
        start = np.where(trigger, t, state.get("echo_start", 0.))
        state["echo_start"], state["echo_level"] = start, activity
        delay = 1.25 * (1 - activity) ** 2
        phase = (t - start - delay) * (2 * np.pi / 1.8)
        pulse = (0.5 + 0.5 * np.cos(phase)) ** (10 - 4 * beat)
        wave = np.sqrt(activity) * (0.12 + 0.76 * pulse)
    rgb = np.column_stack((0.13 * tide + 0.68 * wave ** 2, 0.6 * tide + 0.93 * wave, tide + wave * (0.8 + 0.1 * air)))
    return _finalize_rgb(255 * rgb, params)


def effect_fireflies(xyz: np.ndarray, t: float, params: dict[str, Any]) -> np.ndarray:
    """Warm flecks with stable independent phases and a slower shared drift."""
    x, y, z = _normalize_bbox(xyz).T
    t *= float(params.get("speed", 1.0))
    beat, swell, air = params.get("_music", (0., 0., 0.))
    seed = 177 * x + 313 * y + 241 * z
    drift = 0.5 + 0.5 * np.cos(4 * x + 6 * z - 0.9 * t + swell)
    blink = 0.5 + 0.5 * np.sin(seed + t * (1.85 + 0.75 * np.cos(seed * 0.73)) + 0.35 * air)
    glow = params.get("_activity", 0.) * (0.62 + 0.25 * drift + 0.12 * beat)
    light = 0.015 + 0.10 * blink ** 14 + glow * (0.10 + 0.90 * blink ** 5)
    rgb = np.column_stack((light, light * (0.5 + 0.35 * drift), light * (0.04 + 0.24 * light)))
    return _finalize_rgb(255 * rgb, params)


def effect_axis_test(xyz: np.ndarray, _t: float, _params: dict[str, Any]) -> np.ndarray:
    """Direct spatial XYZ -> RGB mapping for instant visual calibration sanity checks."""
    p = _normalize_bbox(xyz)
    if music := _params.get("_music"):
        # Bend the three gradients without moving their calibrated endpoints.
        p += (1 - p * p) * np.asarray(music, dtype=np.float32) * 0.30
    rgb = np.clip((p + 1.0) * 0.5, 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


from ledmap.engine.group_show import GROUP_SHOW_DEFAULTS, effect_group_show
from ledmap.engine.plane_corridor import PLANE_CORRIDOR_DEFAULTS, effect_plane_corridor


BUILTIN_EFFECTS: dict[str, dict[str, Any]] = {
    "group_show": {
        "id": "group_show",
        "name": "Multi-Group Show",
        "description": "Run independent animations and isolated parallel planes simultaneously across painted LED groups.",
        "fn": effect_group_show,
        "defaults": dict(GROUP_SHOW_DEFAULTS),
        "wants_ctx": True,
    },
    "plane_corridor": {
        "id": "plane_corridor",
        "name": "Parallel Planes Studio",
        "description": "Drag 2 parallel 3D planes (Ceiling/Floor) to clip & run shooting stars, rain, embers, or beams between them.",
        "fn": effect_plane_corridor,
        "defaults": dict(PLANE_CORRIDOR_DEFAULTS),
        "wants_ctx": True,
    },
    "sweep_plane": {
        "id": "sweep_plane",
        "name": "3D Sweeping Plane",
        "description": "Flat plane of light sweeping through 3D space (great for verifying calibration).",
        "fn": effect_sweep_plane,
        "defaults": {"speed": 0.7, "thickness": 0.22, "axis": "y", "hue": 0.55},
    },
    "expanding_sphere": {
        "id": "expanding_sphere",
        "name": "Expanding 3D Sphere",
        "description": "Spherical shockwaves radiating outward from a 3D origin.",
        "fn": effect_expanding_sphere,
        "defaults": {"speed": 1.0, "scale": 2.4, "origin_x": 0.0, "origin_y": 0.0, "origin_z": 0.0},
    },
    "plasma_3d": {
        "id": "plasma_3d",
        "name": "3D Volumetric Plasma",
        "description": "Smooth 3D interference waves flowing through all mapped controllers.",
        "fn": effect_plasma_3d,
        "defaults": {"speed": 0.8, "scale": 2.4},
    },
    "helix_vortex": {
        "id": "helix_vortex",
        "name": "3D Rainbow Vortex",
        "description": "Cylindrical rainbow helix spinning in 3D space.",
        "fn": effect_helix_vortex,
        "defaults": {"speed": 1.0, "scale": 2.0, "reverse": True},
    },
    "rising_embers": {
        "id": "rising_embers",
        "name": "3D Rising Embers",
        "description": "Volumetric fire and rising sparks drifting upward.",
        "fn": effect_rising_embers,
        "defaults": {"speed": 1.1, "scale": 3.0},
    },
    "axis_test": {
        "id": "axis_test",
        "name": "XYZ Axis Test (RGB)",
        "description": "Maps X->Red, Y->Green, Z->Blue directly across the 3D bounding box.",
        "fn": effect_axis_test,
        "defaults": {},
    },
    "living_forest": {
        "id": "living_forest",
        "name": "Living Forest",
        "description": "A canopy of breathing jade opens into amber where Acoustic Field hears activity.",
        "fn": effect_living_forest,
        "defaults": {"speed": 1.0, "idle_brightness": 0.12},
    },
    "echoes": {
        "id": "echoes",
        "name": "Echoes",
        "description": "Sound sends ripples of light across the contours of the Acoustic Field.",
        "fn": effect_echoes,
        "defaults": {"speed": 1.0},
        "wants_ctx": True,
    },
    "fireflies": {
        "id": "fireflies",
        "name": "Fireflies",
        "description": "Soft clusters of gold wink awake near active microphones.",
        "fn": effect_fireflies,
        "defaults": {"speed": 1.0},
    },
}


def _render_accepts_ctx(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos_count += 1
    return pos_count >= 4


def load_custom_effects(
    custom_dir: Path,
    *,
    scope: str = "custom",
    errors_out: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Hot-load user .py files defining render(xyz, t, params[, ctx])."""
    out: dict[str, dict[str, Any]] = {}
    if not custom_dir.exists():
        return out
    prefix = "scene" if scope == "scene" else "custom"
    for py_file in sorted(custom_dir.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        eid = f"{prefix}:{py_file.stem}"
        try:
            spec = importlib.util.spec_from_file_location(f"{prefix}_eff_{py_file.stem}", py_file)
            if not spec or not spec.loader:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "render", None)
            if callable(fn):
                out[eid] = {
                    "id": eid,
                    "name": getattr(mod, "NAME", py_file.stem.replace("_", " ").title()),
                    "description": getattr(mod, "DESCRIPTION", "Custom Python 3D effect"),
                    "fn": fn,
                    "defaults": dict(getattr(mod, "DEFAULTS", {})),
                    "scope": scope,
                    "wants_ctx": _render_accepts_ctx(fn),
                    "source_filename": py_file.name,
                    "source_path": str(py_file),
                }
            elif errors_out is not None:
                errors_out[eid] = f"{py_file.name}: missing callable render(xyz, t, params[, ctx]) function"
        except Exception:
            if errors_out is not None:
                tb = traceback.format_exc(limit=4).strip()
                errors_out[eid] = tb[-1200:]
            continue
    return out
