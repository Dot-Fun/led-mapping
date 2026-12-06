"""Eternal Sunset — a mackerel sky set on fire from below, looping through the whole evening.

Physical model (all fields are continuous world-space 3D, no controller names):
  - A rippled altocumulus deck: three anisotropic macro cloud modes plus two fine ripple
    modes, domain-warped, stacked in height so the streaks run diagonally across the venue.
  - Light from a sun at or under the horizon: clouds inside the lit height band burn
    gold -> vermilion -> rose toward the terminator, clouds outside it fall to slate-indigo
    shadow, and the gaps show the sky gradient (gold horizon -> blush -> mauve -> blue).
  - Four evening epochs drift for ever: Golden Hour (sun orb, crepuscular rays, backlit
    clouds with gold linings), Fire (the full under-lit blaze against slate blue),
    Rose Afterglow (pink light climbs to the top while dusk rises from below) and
    Blue Hour (an ember line at the horizon under sapphire sky and first stars).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

NAME = "Eternal Sunset"
DESCRIPTION = (
    "A rippled mackerel sky lit from below: blazing coral and gold cloud streaks against "
    "slate-blue dusk, drifting for ever through Golden Hour, Fire, Rose Afterglow and Blue Hour."
)
DEFAULTS = {
    "speed": 1.0,
    "fire": 0.85,
    "clouds": 0.6,
    "rays": 0.7,
    "stars": 0.6,
    "hour": 0.0,
}

_TWO_PI = 2.0 * math.pi
_EPOCH_SECONDS = 200.0
_STATE_KEY = "eternal_sunset_topo"

# Color stops per epoch: horizon, blush, mauve, sky_low, sky_high, shadow, lit_low, lit_mid,
# lit_top, crest. Dim stops keep unused channels at exactly 0.0 so shadows do not dither.
_EPOCH_COLORS = np.array(
    [
        [  # 0 Golden Hour
            (1.00, 0.74, 0.20), (1.00, 0.40, 0.16), (0.62, 0.12, 0.52), (0.04, 0.36, 0.95),
            (0.00, 0.12, 0.66), (0.10, 0.00, 0.26), (1.00, 0.62, 0.08), (1.00, 0.40, 0.03),
            (1.00, 0.22, 0.06), (1.00, 0.74, 0.16),
        ],
        [  # 1 Fire
            (1.00, 0.68, 0.24), (1.00, 0.30, 0.14), (0.50, 0.08, 0.50), (0.10, 0.28, 0.92),
            (0.00, 0.09, 0.58), (0.05, 0.00, 0.20), (1.00, 0.52, 0.10), (1.00, 0.30, 0.12),
            (1.00, 0.14, 0.20), (1.00, 0.64, 0.28),
        ],
        [  # 2 Rose Afterglow
            (1.00, 0.50, 0.22), (1.00, 0.20, 0.24), (0.56, 0.06, 0.60), (0.22, 0.12, 0.80),
            (0.08, 0.03, 0.52), (0.20, 0.00, 0.36), (1.00, 0.40, 0.14), (1.00, 0.10, 0.24),
            (0.86, 0.05, 0.56), (1.00, 0.62, 0.45),
        ],
        [  # 3 Blue Hour
            (1.00, 0.60, 0.14), (0.90, 0.14, 0.12), (0.34, 0.00, 0.50), (0.00, 0.20, 0.85),
            (0.00, 0.05, 0.42), (0.00, 0.00, 0.08), (1.00, 0.42, 0.04), (0.80, 0.05, 0.10),
            (0.42, 0.00, 0.42), (1.00, 0.70, 0.34),
        ],
    ],
    dtype=np.float32,
)
# Scalars per epoch: lit band low edge, lit band high edge, backlit lining, stars, rays.
_EPOCH_SCALARS = np.array(
    [
        [-0.50, 1.40, 0.90, 0.00, 1.00],
        [-0.50, 0.72, 0.20, 0.00, 0.55],
        [0.30, 1.10, 0.00, 0.25, 0.15],
        [-0.50, 0.30, 0.00, 1.00, 0.00],
    ],
    dtype=np.float32,
)
_SKY_STOPS = np.array([0.10, 0.24, 0.38, 0.52, 1.0], dtype=np.float32)
_LIT_STOPS = np.array([0.0, 0.45, 1.0], dtype=np.float32)
_C_SUN_CORE = np.array([1.00, 0.84, 0.42], dtype=np.float32)
_C_STAR_WARM = np.array([1.00, 0.80, 0.46], dtype=np.float32)
_C_STAR_ICE = np.array([0.56, 0.84, 1.00], dtype=np.float32)

# Horizontal unit vector toward the sun, and its horizontal perpendicular.
_SUN_H = np.array([0.92, 0.0, 0.39], dtype=np.float32)
_SUN_P = np.array([-0.39, 0.0, 0.92], dtype=np.float32)

# Cloud coordinates are (x, height in [0, 1], z), so band counts follow the venue height.
# Domain-warp modes (wave vector, displacement) and their phase rates in rad/s.
_K_WARP = np.array(
    [(2.6, 2.0, -0.5), (-1.7, 3.1, 0.6), (3.4, -2.4, 0.8), (-2.2, 1.5, -0.3)], dtype=np.float32
)
_U_WARP = np.array(
    [(0.10, 0.05, 0.06), (-0.09, 0.04, 0.08), (0.07, -0.05, 0.07), (0.08, 0.04, -0.08)],
    dtype=np.float32,
)
_F_WARP = np.array([0.031, -0.043, 0.027, -0.049], dtype=np.float64)
_O_WARP = np.array([0.4, 1.9, 3.3, 5.0], dtype=np.float64)
# Cloud modes: 3 macro masses, 2 fine ripples, 1 light wave that runs along the streaks and
# 1 slow cross mode that breaks the bands into finite streaks.
# The height component dominates so the streaks stack in height, every mode tilts the same
# way so they read as diagonal streaks, and depth varies slowly so the deck stays coherent
# when a viewer sees every depth layer at once.
_K_CLOUD = np.array(
    [
        (2.0, 13.0, 0.35),
        (9.0, 16.0, -0.30),
        (2.8, 8.0, 0.25),
        (6.0, 30.0, 0.50),
        (17.0, 34.0, -0.45),
        (2.6, 1.0, 0.60),
        (4.6, -3.0, 0.50),
    ],
    dtype=np.float32,
)
_F_CLOUD = np.array([0.055, -0.071, 0.044, 0.17, -0.21, -0.55, 0.038], dtype=np.float64)
_O_CLOUD = np.array([0.2, 1.4, 2.9, 4.1, 5.3, 0.9, 3.6], dtype=np.float64)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    u = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _mod2pi(t64: float, freqs64: np.ndarray, offsets64: np.ndarray) -> np.ndarray:
    """Reduce phases modulo 2*pi in float64 so months of uptime lose no precision."""
    return np.mod(t64 * freqs64 + offsets64, _TWO_PI).astype(np.float32)


def _ramp(x: np.ndarray, stops: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Piecewise-linear color ramp -> (N, 3) float32."""
    return np.stack([np.interp(x, stops, colors[:, c]) for c in range(3)], axis=1).astype(np.float32)


def _build_topology(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    """Precompute scale-free coordinates, dense-cluster damping and the star set."""
    n = len(pts)
    lo = np.percentile(pts, 2.0, axis=0)
    hi = np.percentile(pts, 98.0, axis=0)
    center = (0.5 * (lo + hi)).astype(np.float32)
    spread = np.percentile(pts, 90.0, axis=0) - np.percentile(pts, 10.0, axis=0)
    half_scale = max(0.35, 0.6 * float(np.max(spread)))
    p = ((pts - center[None, :]) / np.float32(half_scale)).astype(np.float32)
    y_span = max(0.1 * half_scale, float(hi[1] - lo[1]))
    y01 = np.clip((pts[:, 1] - lo[1]) / y_span, 0.0, 1.0).astype(np.float32)

    sun_h = p @ _SUN_H

    density_gain = np.ones(n, dtype=np.float32)
    if n > 8:
        sq = np.sum(pts * pts, axis=1)
        counts = np.ones(n, dtype=np.float32)
        rad2 = np.float32((0.060 * half_scale) ** 2)
        for s0 in range(0, n, 512):
            blk = sq[s0 : s0 + 512, None] + sq[None, :] - 2.0 * (pts[s0 : s0 + 512] @ pts.T)
            counts[s0 : s0 + 512] = np.maximum(1.0, np.sum(blk < rad2, axis=1))
        excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
        density_gain = np.clip(1.0 / np.sqrt(excess), 0.36, 1.0).astype(np.float32)

    rng = np.random.default_rng(20261205)
    star_idxs = np.flatnonzero(rng.random(n) < 0.10)
    ns = len(star_idxs)
    return {
        "key": key,
        "p": p,
        "pc": np.stack([p[:, 0], y01, p[:, 2]], axis=1),
        "y01": y01,
        "sun_h": (sun_h - np.median(sun_h)).astype(np.float32),
        "sun_p": (p @ _SUN_P).astype(np.float32),
        "y_bottom": float((lo[1] - center[1]) / half_scale),
        "y_span": float(y_span / half_scale),
        "density_gain": density_gain,
        "star_idxs": star_idxs,
        "star_freq": rng.uniform(0.9, 2.1, size=ns).astype(np.float64),
        "star_phase": rng.uniform(0.0, _TWO_PI, size=ns).astype(np.float64),
        "star_col": np.where(rng.random(ns)[:, None] < 0.4, _C_STAR_WARM[None, :], _C_STAR_ICE[None, :]),
    }


def _evening(t64: float, hour: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the epoch position [0, 4) and the blended color stops and scalars."""
    n_ep = len(_EPOCH_COLORS)
    if hour > 0.015:
        pos = ((hour - 0.015) / 0.985) * (n_ep - 1)
    else:
        pos = (t64 / _EPOCH_SECONDS + 0.35) % float(n_ep)
    i0 = int(math.floor(pos)) % n_ep
    i1 = (i0 + 1) % n_ep
    frac = pos - math.floor(pos)
    w = 0.5 - 0.5 * math.cos(math.pi * frac)
    w = np.float32(0.5 - 0.5 * math.cos(math.pi * w))
    colors = _EPOCH_COLORS[i0] * (1.0 - w) + _EPOCH_COLORS[i1] * w
    scalars = _EPOCH_SCALARS[i0] * (1.0 - w) + _EPOCH_SCALARS[i1] * w
    return float(pos), colors, scalars


def _sun_altitude(pos: float) -> float:
    """Sun height as a fraction of scene height: sinks through Golden Hour, returns before it."""
    if pos < 1.2:
        return 0.30 - 0.65 * (pos / 1.2)
    if pos > 3.55:
        return -0.35 + 0.65 * float(_smoothstep(3.55, 4.0, pos))
    return -0.35


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Eternal Sunset onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    fire = float(np.clip(params.get("fire", DEFAULTS["fire"]), 0.0, 1.5))
    cover = float(np.clip(params.get("clouds", DEFAULTS["clouds"]), 0.0, 1.5))
    rays_ctrl = float(np.clip(params.get("rays", DEFAULTS["rays"]), 0.0, 1.5))
    stars_ctrl = float(np.clip(params.get("stars", DEFAULTS["stars"]), 0.0, 1.5))
    hour = float(np.clip(params.get("hour", DEFAULTS["hour"]), 0.0, 1.0))
    t64 = float(t) * max(0.0, float(params.get("speed", 1.0)))

    state = getattr(ctx, "state", None) if ctx is not None else None
    if state is None:
        state = {}
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
    topo = state.get(_STATE_KEY)
    if topo is None or topo["key"] != key:
        topo = _build_topology(pts, key)
        state[_STATE_KEY] = topo

    p: np.ndarray = topo["p"]
    y01: np.ndarray = topo["y01"]
    pos, col, (b_lo, b_hi, lining, stars_w, rays_w) = _evening(t64, hour)

    # ── 1. Rippled cloud deck ────────────────────────────────────────────────────────────────
    pc: np.ndarray = topo["pc"]
    warp = np.cos(pc @ _K_WARP.T + _mod2pi(t64, _F_WARP, _O_WARP)[None, :]) @ _U_WARP
    octs = np.cos((pc + warp) @ _K_CLOUD.T + _mod2pi(t64, _F_CLOUD, _O_CLOUD)[None, :])
    macro = 0.45 * octs[:, 0] + 0.30 * octs[:, 1] + 0.25 * octs[:, 2] + 0.22 * octs[:, 6]
    ripple = 0.60 * octs[:, 3] + 0.40 * octs[:, 4]
    # Height above the horizon, tilted so the fire climbs higher on the sun side.
    elev = y01 - np.float32(0.16) * np.clip(topo["sun_h"], -1.2, 1.2)
    field = macro + 0.42 * ripple + np.float32((cover - 0.5) * 0.9)
    cloud = _smoothstep(0.0, 0.18, field)
    core = _smoothstep(0.12, 0.50, field)
    crest = 0.5 + 0.5 * ripple

    # ── 2. Lit band: above the terminator only the densest streak cores still catch light ────
    breath = 0.05 * math.sin(math.fmod(t64 * 0.047, _TWO_PI))
    reach = np.float32(b_hi + breath) - elev + 0.30 * (0.7 * macro + 0.5 * ripple)
    in_band = _smoothstep(b_lo - 0.12, b_lo + 0.12, elev + 0.10 * octs[:, 1]) * _smoothstep(-0.18, 0.18, reach)
    lit = in_band * (1.0 - np.float32(0.92 * lining) * core)

    # ── 3. Sky gaps, shadowed cloud and under-lit cloud, composed by occlusion ───────────────
    sky = _ramp(np.clip(elev, 0.0, 1.0), _SKY_STOPS, col[0:5])
    sky *= (1.0 - np.float32(0.20) * _smoothstep(0.0, 0.5, elev))[:, None]

    lo_edge = max(float(b_lo), 0.0)
    u_lit = np.clip((elev - lo_edge) / max(0.2, min(float(b_hi), 1.0) - lo_edge), 0.0, 1.0)
    wave = 0.86 + 0.14 * octs[:, 5]
    lit_rgb = _ramp(u_lit, _LIT_STOPS, col[6:9]) * ((0.35 + 0.65 * crest) * wave)[:, None]
    hot = (_smoothstep(0.38, 0.62, crest) * np.clip(0.60 + 0.60 * (1.0 - u_lit), 0.0, 1.0))[:, None]
    lit_rgb = lit_rgb * (1.0 - hot) + col[9][None, :] * hot
    lit_rgb *= np.float32(0.75 + 0.65 * fire)

    # A dark seam at each edge keeps warm and cool from averaging to grey.
    shadow_rgb = col[5][None, :] * (1.0 - 0.55 * core)[:, None]
    cloud_rgb = shadow_rgb * (1.0 - lit)[:, None] + lit_rgb * lit[:, None]
    rgb = sky * (1.0 - cloud)[:, None] + cloud_rgb * cloud[:, None]
    rgb *= ((1.0 - 1.2 * lit * (1.0 - lit) * cloud) * (1.0 - 3.2 * cloud * (1.0 - cloud)))[:, None]

    # ── 4. Sun orb and crepuscular rays fanning from it ──────────────────────────────────────
    alt = _sun_altitude(pos)
    da = topo["sun_p"] - np.float32(0.25)
    db = p[:, 1] - np.float32(topo["y_bottom"] + alt * topo["y_span"])
    ray_gain = rays_ctrl * float(rays_w)
    if ray_gain > 0.01:
        theta = np.arctan2(db, da)
        fan = 0.5 + 0.5 * np.cos(
            7.0 * theta
            + np.float32(math.fmod(t64 * 0.11, _TWO_PI))
            + 1.3 * np.sin(2.0 * theta + np.float32(math.fmod(t64 * 0.07, _TWO_PI)))
        )
        shaft = fan * fan * fan * _smoothstep(0.0, 0.25, db) / (1.0 + 0.6 * (da * da + db * db))
        rgb *= (1.0 + np.float32(1.1 * ray_gain) * shaft - np.float32(0.25 * ray_gain))[:, None]

    sun_vis = float(_smoothstep(-0.30, -0.05, alt))
    if sun_vis > 0.01:
        dh = topo["sun_h"] - np.float32(0.2)
        d2 = da * da + db * db + np.float32(0.5) * dh * dh
        corona = np.exp(-d2 / np.float32(0.14)) * np.float32(sun_vis)
        heart = np.exp(-d2 / np.float32(0.022)) * np.float32(sun_vis)
        rgb *= (1.0 - np.float32(0.85) * np.clip(corona + heart, 0.0, 1.0))[:, None]
        rgb += col[6][None, :] * (corona * np.float32(1.05))[:, None] + _C_SUN_CORE[None, :] * heart[:, None]

    # ── 5. First stars in the dark upper sky ─────────────────────────────────────────────────
    star_gain = stars_ctrl * float(stars_w)
    star_idxs: np.ndarray = topo["star_idxs"]
    if star_gain > 0.01 and len(star_idxs) > 0:
        s1 = 0.5 + 0.5 * np.sin(_mod2pi(t64, topo["star_freq"], topo["star_phase"]))
        s2 = 0.5 + 0.5 * np.cos(_mod2pi(t64, topo["star_freq"] * 0.618, topo["star_phase"] * 1.37))
        twinkle = (s1 * s1 * s1 * s1) * (s2 * s2)
        dark = _smoothstep(0.30, 0.60, elev[star_idxs]) * (1.0 - lit[star_idxs] * cloud[star_idxs])
        rgb[star_idxs] += topo["star_col"] * (twinkle * dark * np.float32(1.5 * star_gain))[:, None]

    # ── 6. Dense-cluster damping, hue-preserving contrast and a smooth dark floor ────────
    rgb *= topo["density_gain"][:, None]
    peak = np.maximum(rgb.max(axis=1, keepdims=True), np.float32(1e-4))
    v = np.minimum(peak, np.float32(1.0))
    # Hue-preserving S-curve on value: shadows sink, crests glow.
    rgb *= (np.float32(0.15) * v + np.float32(0.85) * _smoothstep(0.08, 0.86, v)) / peak
    out = np.maximum(rgb, np.float32(0.0)) * np.float32(255.0)
    u_low = np.clip((out - np.float32(2.4)) * np.float32(0.32), 0.0, 1.0)
    out *= np.where(out < np.float32(5.5), u_low * u_low * (3.0 - 2.0 * u_low), np.float32(1.0))

    if as_f32:
        return np.clip(out, 0.0, 255.0).astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
