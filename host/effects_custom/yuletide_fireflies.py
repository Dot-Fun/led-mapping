"""Yuletide Fireflies: concentrated warm-gold fireflies beneath an organic Christmas canopy.

Choreographs two jewel-sharp, viewer-legible 3D layers tailored to any mapped venue:

1. Arched, Undulating 3D Christmas Canopy:
   - Asymmetric, sculpted bough arch rising over the center firefly clearing and
     sweeping gently lower along outer evergreen boughs (zero flat horizon cuts).
   - Lush 3D forest spruce pine (`~55%`), spherical ruby-berry ornament clusters & holly
     swags (`~30%`, steep alpha occlusion = zero mud), and warm 2700K candlelight gold
     highlights (`~15%`) with zero purple overlap or stark cool-white tubes.
2. Concentrated, Lower-Green Synchronous Fireflies Beneath:
   - Derived from Midsummer Synchrony's spatial Kuramoto swarm physics, shifted
     warmer (lowered green to honey-gold / amber cores), tightened into smaller
     concentrated pinpoints, and smoothed with soft bioluminescent rise/fall envelopes
     for liquid motion (`temporal_p99 <= 14.0/255`).
   - Fast vectorized masked updates keep render latency well inside DDP frame budgets.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

NAME = "Yuletide Fireflies"
DESCRIPTION = (
    "Concentrated warm honey-gold synchronous fireflies drifting beneath an "
    "arched evergreen pine, ruby-berry, and candlelight champagne Christmas canopy."
)
DEFAULTS = {
    "speed": 1.0,
    "swarm": 0.85,
    "sync": 0.85,
    "canopy": 0.88,
    "canopy_height": 0.56,
    "cycle_offset": 0.0,
}

CYCLE_S = 150.0
CHAPTER_CYCLE_S = 270.0
MAX_FLIES = 290
FLASH_PERIOD_S = 1.60
BURST_ON, BURST_LEN = 6, 9
MAX_DROPS = 20
MAX_RIPPLES = 14
MAX_EVENTS = 4

_CANOPY_TOKENS = ("perl4", "ammo6", "ammo8", "ammo4")

# Firefly palette: lowered green relative to chartreuse (~0.62R, 1.0G) -> warm honey-gold -> amber
_C_FIREFLY_BODY = np.array([1.00, 0.65, 0.02], dtype=np.float32)
_C_FIREFLY_WARM = np.array([1.00, 0.40, 0.02], dtype=np.float32)
_C_FIREFLY_CORE = np.array([1.00, 0.90, 0.52], dtype=np.float32)

# Midnight cobalt-frost accents below so small concentrated golden fireflies dominate
_C_WINTER_INDIGO = np.array([0.02, 0.14, 0.46], dtype=np.float32)
_C_FROST_RIB = np.array([0.08, 0.48, 0.98], dtype=np.float32)
_C_FROST_DEW = np.array([0.40, 0.86, 1.00], dtype=np.float32)

# Christmas canopy jewel palette (pure spruce green, ruby berry crimson, 2700K candlelight gold)
_C_PINE_DEEP = np.array([0.00, 0.58, 0.11], dtype=np.float32)
_C_PINE_BRIGHT = np.array([0.06, 1.00, 0.22], dtype=np.float32)
_C_PINE_MOSS = np.array([0.30, 1.00, 0.36], dtype=np.float32)
_C_RUBY_DEEP = np.array([0.92, 0.00, 0.04], dtype=np.float32)
_C_RUBY_BRIGHT = np.array([1.00, 0.22, 0.12], dtype=np.float32)
_C_CANDLE_GOLD = np.array([1.00, 0.78, 0.24], dtype=np.float32)
_C_STARLIGHT = np.array([1.00, 0.89, 0.50], dtype=np.float32)


def _phase(t: float, rate: float, offset: float = 0.0) -> float:
    """Reduce scalar temporal phase modulo 2*pi in float64 before float32 evaluation."""
    return float(math.fmod(float(t) * rate + offset, 2.0 * math.pi))


def _phase_vec(t: float, freqs: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Reduce vectorized temporal phases modulo 2*pi in float64 with zero wrap discontinuities."""
    ph = np.mod(
        np.float64(t) * np.float64(2.0 * math.pi) * freqs.astype(np.float64) + offsets.astype(np.float64),
        2.0 * math.pi,
    )
    return ph.astype(np.float32)


def _smoothstep(e0: float, e1: float, x: Any) -> Any:
    denom = max(1e-6, e1 - e0)
    v = np.clip((np.asarray(x, dtype=np.float32) - e0) / denom, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def _norm_01(vals: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    if len(vals) == 0:
        return np.zeros(0, dtype=np.float32)
    lo = float(np.percentile(vals, lo_pct))
    hi = float(np.percentile(vals, hi_pct))
    if hi - lo < 1e-5:
        return np.full(len(vals), 0.5, dtype=np.float32)
    return np.clip((vals - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _smooth_1d(vals: np.ndarray, win: int = 7) -> np.ndarray:
    n = len(vals)
    if n < 3:
        return vals.copy()
    w = min(win, n if n % 2 == 1 else n - 1)
    if w < 3:
        return vals.copy()
    pad = w // 2
    padded = np.pad(vals, (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=np.float32) / float(w)
    return np.convolve(padded, kernel, mode="valid")


def _find_prominent_extrema(y: np.ndarray, min_swing: float) -> list[tuple[int, str]]:
    n = len(y)
    if n < 6:
        return []
    extrema: list[tuple[int, str]] = []
    cur_type: str | None = None
    hi_i, hi_v = 0, float(y[0])
    lo_i, lo_v = 0, float(y[0])

    for i in range(1, n):
        v = float(y[i])
        if cur_type is None:
            if v > hi_v:
                hi_v, hi_i = v, i
            if v < lo_v:
                lo_v, lo_i = v, i
            if hi_v - v >= min_swing:
                extrema.append((hi_i, "peak"))
                cur_type = "seeking_trough"
                lo_i, lo_v = i, v
            elif v - lo_v >= min_swing:
                extrema.append((lo_i, "trough"))
                cur_type = "seeking_peak"
                hi_i, hi_v = i, v
        elif cur_type == "seeking_trough":
            if v < lo_v:
                lo_v, lo_i = v, i
            elif v - lo_v >= min_swing:
                extrema.append((lo_i, "trough"))
                cur_type = "seeking_peak"
                hi_i, hi_v = i, v
        else:
            if v > hi_v:
                hi_v, hi_i = v, i
            elif hi_v - v >= min_swing:
                extrema.append((hi_i, "peak"))
                cur_type = "seeking_trough"
                lo_i, lo_v = i, v

    if cur_type == "seeking_trough" and (not extrema or lo_i > extrema[-1][0] + 3):
        extrema.append((lo_i, "trough"))
    elif cur_type == "seeking_peak" and (not extrema or hi_i > extrema[-1][0] + 3):
        extrema.append((hi_i, "peak"))

    if extrema:
        first_i, first_kind = extrema[0]
        if first_i >= 5:
            extrema.insert(0, (0, "trough" if first_kind == "peak" else "peak"))
        last_i, last_kind = extrema[-1]
        if (n - 1) - last_i >= 5:
            extrema.append((n - 1, "trough" if last_kind == "peak" else "peak"))
    else:
        extrema = [
            (0, "peak" if y[0] >= y[-1] else "trough"),
            (n - 1, "trough" if y[0] >= y[-1] else "peak"),
        ]
    return extrema


def _finalize_rgb(rgb_f32: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Apply smooth anti-chatter shadow floor (< 5.2/255 -> 0) and honor _float32 flag."""
    mx = rgb_f32.max(axis=1, keepdims=True)
    anti_chatter = np.clip((mx - 5.2) / 7.5, 0.0, 1.0)
    rgb = rgb_f32 * anti_chatter
    clipped = np.clip(rgb, 0.0, 255.0)
    if params.get("_float32"):
        return clipped.astype(np.float32, copy=False)
    return np.rint(clipped).astype(np.uint8)


def _coupling_schedule(u: float, sync: float) -> tuple[float, float]:
    ramp = 0.45 * _smoothstep(0.24, 0.40, u) + 0.55 * _smoothstep(0.50, 0.63, u)
    k = 2.25 * (sync / 0.85) * ramp * (1.0 - _smoothstep(0.80, 0.88, u))
    noise = 0.14 + 1.55 * _smoothstep(0.80, 0.86, u) * (1.0 - _smoothstep(0.93, 0.99, u))
    return float(k), float(noise)


def _flash_pulse(theta: np.ndarray) -> np.ndarray:
    """Gentle cosine bioluminescent ignition curve so peaks glow smoothly without strobe hops."""
    p = np.mod(theta, 2.0 * np.pi) / (2.0 * np.pi)
    rise = 0.5 * (1.0 - np.cos(np.pi * np.clip(p / 0.14, 0.0, 1.0)))
    tail = np.exp(-np.maximum(0.0, p - 0.14) / 0.11)
    return np.where(p < 0.14, rise, tail).astype(np.float32)


def _topo_key(pts: np.ndarray, ctx: Any) -> tuple[int, bytes, int]:
    sig = hashlib.blake2b(np.ascontiguousarray(pts, dtype=np.float32).tobytes(), digest_size=8).digest()
    cids = tuple(getattr(ctx, "controller_ids", ()) or ()) if ctx is not None else ()
    return (len(pts), sig, hash(cids))


def _build_topology(pts: np.ndarray, ctx: Any, key: tuple[int, bytes, int]) -> dict[str, Any]:
    n = len(pts)
    masks_by_id: dict[str, np.ndarray] = getattr(ctx, "masks_by_id", {}) or {}
    controller_names: list[str] = getattr(ctx, "controller_names", []) or []
    led_indices = np.asarray(getattr(ctx, "led_indices", np.arange(n)), dtype=np.int32)
    if len(led_indices) != n:
        led_indices = np.arange(n, dtype=np.int32)
    bus_lengths: dict[str, list[int]] = getattr(ctx, "bus_lengths", {}) or {}

    drop_id = np.full(n, -1, dtype=np.int32)
    drop_s = np.zeros(n, dtype=np.float32)
    drop_xz: list[tuple[float, float]] = []
    ring_mask = np.zeros(n, dtype=bool)
    art_mask = np.zeros(n, dtype=bool)
    tree_mask = np.zeros(n, dtype=bool)
    stair_mask = np.zeros(n, dtype=bool)

    for cid, c_mask in masks_by_id.items():
        idxs = np.flatnonzero(c_mask)
        if len(idxs) == 0:
            continue
        cname = controller_names[int(idxs[0])].lower() if int(idxs[0]) < len(controller_names) else ""
        c_lidx = led_indices[idxs]
        buses = bus_lengths.get(cid) or [int(c_lidx.max()) + 1]

        if any(tok in cname for tok in _CANOPY_TOKENS) and len(idxs) >= 6:
            bus_off = 0
            for blen in buses:
                b_end = bus_off + int(blen)
                local = idxs[(c_lidx >= bus_off) & (c_lidx < b_end)]
                bus_off = b_end
                if len(local) < 6:
                    continue
                local = local[np.argsort(led_indices[local])]
                y_raw = pts[local, 1]
                y_smooth = _smooth_1d(y_raw, win=7)
                span = float(np.percentile(y_smooth, 95) - np.percentile(y_smooth, 5))
                extrema = _find_prominent_extrema(y_smooth, min_swing=max(0.08, 0.18 * span))
                for k in range(len(extrema) - 1):
                    i0, i1 = extrema[k][0], extrema[k + 1][0]
                    if i1 - i0 < 4:
                        continue
                    seg = local[i0 : i1 + 1]
                    seg_y = y_raw[i0 : i1 + 1]
                    y_hi, y_lo = float(np.percentile(seg_y, 96)), float(np.percentile(seg_y, 4))
                    if y_hi - y_lo < 0.05:
                        continue
                    drop_id[seg] = len(drop_xz)
                    drop_s[seg] = np.clip((y_hi - seg_y) / (y_hi - y_lo), 0.0, 1.0)
                    drop_xz.append((float(np.median(pts[seg, 0])), float(np.median(pts[seg, 2]))))
        elif ("ammo15" in cname or "belle tent" in cname or "bell tent" in cname) and len(buses) >= 2:
            b0, b1 = int(buses[0]), int(buses[1])
            ring_start = 635 if b1 >= 600 else max(20, b1 - max(40, int(round(b1 * 0.153))))
            ring_mask[idxs[(c_lidx - b0) >= ring_start]] = True
        elif ("art space" in cname or "tuirya" in cname) and len(idxs) >= 20:
            art_mask[idxs] = True
        elif "stair" in cname:
            if len(buses) >= 2:
                tree_mask[idxs[c_lidx < int(buses[0])]] = True
                stair_mask[idxs[c_lidx >= int(buses[0])]] = True
            else:
                stair_mask[idxs] = True

    span_vec = np.ptp(pts, axis=0)
    scene_span = max(0.35, float(np.linalg.norm(span_vec)))
    y_lo, y_hi = float(np.percentile(pts[:, 1], 2)), float(np.percentile(pts[:, 1], 98))
    if y_hi - y_lo < 1e-4:
        y01 = np.full(n, 0.5, dtype=np.float32)
    else:
        y01 = np.clip((pts[:, 1] - y_lo) / (y_hi - y_lo), 0.0, 1.0).astype(np.float32)

    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    span_safe = np.maximum(span_vec, np.float32(0.25))
    xn = ((pts[:, 0] - center[0]) / (0.5 * span_safe[0])).astype(np.float32)
    zn = ((pts[:, 2] - center[2]) / (0.5 * span_safe[2])).astype(np.float32)

    halo_center = (
        pts[ring_mask].mean(axis=0)
        if ring_mask.any()
        else np.array([np.median(pts[:, 0]), np.percentile(pts[:, 1], 10), np.percentile(pts[:, 2], 15)], dtype=np.float32)
    )
    hx = pts[:, [0, 2]] - halo_center[[0, 2]][None, :]
    halo_xz = np.sqrt((hx**2).sum(axis=1)).astype(np.float32)
    halo_ang = np.arctan2(hx[:, 1], hx[:, 0]).astype(np.float32)

    rad_xz = np.sqrt(xn * xn + (zn * np.float32(0.75)) ** 2).astype(np.float32)

    pts_sq = (pts**2).sum(axis=1)
    density_rad = max(0.04, min(0.14, 0.032 * scene_span))
    rad2 = density_rad * density_rad
    count = np.ones(n, dtype=np.float32)
    if n > 1:
        for c0 in range(0, n, 512):
            blk = pts_sq[c0 : c0 + 512, None] + pts_sq[None, :] - 2.0 * (pts[c0 : c0 + 512] @ pts.T)
            count[c0 : c0 + 512] = np.maximum(1.0, (blk < rad2).sum(axis=1))
    med_count = max(1.0, float(np.median(count)))
    rel_density = count / med_count
    dense_damp = np.where(rel_density > 1.8, np.clip(np.sqrt(1.8 / rel_density), 0.30, 1.0), 1.0).astype(np.float32)
    if art_mask.any():
        dense_damp[art_mask] = np.minimum(dense_damp[art_mask], np.float32(0.38))

    base_sigma = max(0.026, min(0.038, 0.0095 * scene_span))
    sigma = base_sigma * np.clip(np.sqrt(med_count / count), 0.38, 1.0)
    inv_2s2 = (1.0 / (2.0 * sigma**2)).astype(np.float32)

    rng = np.random.default_rng(20261204)
    vox_step = 0.080
    lower_pts = pts[y01 < 0.60]
    pool_pts = lower_pts if len(lower_pts) >= 16 else pts
    vox = np.unique(np.floor(pool_pts / vox_step).astype(np.int32), axis=0)
    centers = (vox.astype(np.float32) + 0.5) * vox_step
    n_flies = min(MAX_FLIES, max(8, len(centers) * 2 if n > 12 else n))
    pick = rng.choice(len(centers), size=n_flies, replace=len(centers) < n_flies)
    sub = pool_pts[:: max(1, len(pool_pts) // 2000)]
    d2 = ((centers[pick][:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    homes = sub[np.argmin(d2, axis=1)]
    rng.shuffle(homes)

    hd2 = ((homes[:, None, :] - homes[None, :, :]) ** 2).sum(-1)
    w = (np.exp(-hd2 / (2.0 * (0.14 * scene_span) ** 2)) + 0.02).astype(np.float32)
    np.fill_diagonal(w, 0.0)
    w_row = np.maximum(w.sum(axis=1), np.float32(1e-5))

    cell_q = np.floor(pts / max(0.07, 0.028 * scene_span)).astype(np.int32)
    cell_hash = (
        (cell_q[:, 0] * 73856093) ^ (cell_q[:, 1] * 19349663) ^ (cell_q[:, 2] * 83492791)
    ) & 0xFFFF
    star_phase = ((cell_hash % 1024).astype(np.float32) / 1024.0) * np.float32(2.0 * math.pi)
    star_gate = ((cell_hash % 5) == 0).astype(np.float32)

    art_idxs = np.flatnonzero(art_mask)
    art_idxs = art_idxs[np.argsort(led_indices[art_idxs])]
    stair_idxs = np.flatnonzero(stair_mask)
    stair_u = _norm_01(pts[stair_idxs, 1]) if len(stair_idxs) else np.zeros(0, dtype=np.float32)
    tree_idxs = np.flatnonzero(tree_mask)
    tree_y01 = _norm_01(pts[tree_idxs, 1]) if len(tree_idxs) else np.zeros(0, dtype=np.float32)

    outlier_damp = np.ones(n, dtype=np.float32)
    if len(stair_idxs):
        outlier_damp[stair_idxs] = np.float32(0.72)
    if len(tree_idxs):
        outlier_damp[tree_idxs] = np.float32(0.68)

    leaders = [halo_center]
    if len(stair_idxs):
        leaders.append(pts[stair_idxs[np.argmax(pts[stair_idxs, 1])]])
    if len(tree_idxs):
        leaders.append(pts[tree_idxs].mean(axis=0))
    for k in range(min(3, len(drop_xz))):
        dx, dz = drop_xz[(k * 37) % len(drop_xz)]
        leaders.append(np.array([dx, y_lo, dz], dtype=np.float32))

    art_flies = (
        np.argsort(((homes - pts[art_idxs].mean(axis=0)) ** 2).sum(axis=1))[:7]
        if len(art_idxs)
        else np.zeros(0, dtype=np.int64)
    )

    # Precompute static spatial phase lattices once so render() avoids repeated arithmetic
    lat_arch_offset = (np.float32(0.14) * np.exp(-rad_xz * rad_xz * np.float32(1.4)) - np.float32(0.06) + np.float32(0.09) * zn - np.float32(0.06) * xn).astype(np.float32)
    lat_sc_a = (np.float32(2.3) * xn + np.float32(1.4) * zn).astype(np.float32)
    lat_sc_b = (np.float32(1.9) * zn - np.float32(1.6) * xn).astype(np.float32)
    lat_sw_a = (np.float32(5.2) * halo_xz + np.float32(2.0) * halo_ang).astype(np.float32)
    lat_sw_b = (np.float32(2.8) * (pts[:, 0] + np.float32(0.35) * pts[:, 1]) + np.float32(1.9) * pts[:, 2]).astype(np.float32)
    lat_silk = (np.float32(8.0) * drop_s + drop_id.astype(np.float32) * np.float32(1.7)).astype(np.float32)
    lat_gnd_exp = np.exp(-np.float32(5.5) * y01).astype(np.float32)
    lat_gnd_x = (np.float32(4.6) * xn).astype(np.float32)
    lat_az = (np.float32(3.0) * halo_ang).astype(np.float32)
    lat_bough_a = (np.float32(3.6) * xn + np.float32(2.8) * zn + np.float32(3.2) * y01).astype(np.float32)
    lat_bough_b = (np.float32(4.4) * y01 - np.float32(3.0) * zn + np.float32(2.0) * xn).astype(np.float32)
    lat_tone = (np.float32(5.2) * xn - np.float32(3.8) * zn + np.float32(4.0) * y01).astype(np.float32)
    lat_y_lift = (np.float32(0.84) + np.float32(0.46) * _smoothstep(0.36, 0.90, y01)).astype(np.float32)
    lat_gar_base = (np.float32(3.8) * xn - np.float32(3.2) * zn + np.float32(5.6) * y01).astype(np.float32)
    lat_bauble_a = (np.float32(7.5) * xn + np.float32(3.5) * y01).astype(np.float32)
    lat_bauble_b = (np.float32(7.2) * zn - np.float32(4.2) * y01).astype(np.float32)
    lat_crown = _smoothstep(0.68, 0.96, y01).astype(np.float32)
    lat_shimmer = (np.float32(7.0) * xn + np.float32(5.2) * zn).astype(np.float32)
    low_drop_atten = np.exp(-np.float32(2.8) * y01).astype(np.float32)

    return {
        "topo_key": key,
        "n": n,
        "pts": pts,
        "pts_sq": pts_sq,
        "zn": zn,
        "y01": y01,
        "dense_damp": np.minimum(dense_damp, outlier_damp),
        "inv_2s2": inv_2s2,
        "drop_id": drop_id,
        "drop_s": drop_s,
        "drop_xz": np.array(drop_xz, dtype=np.float32).reshape(-1, 2),
        "num_drops": len(drop_xz),
        "canopy": drop_id >= 0,
        "ring": ring_mask,
        "leaders": np.array(leaders, dtype=np.float32),
        "leader": 0,
        "fly_rows": ~art_mask,
        "art_idxs": art_idxs,
        "art_u": np.linspace(0.0, 1.0, len(art_idxs), dtype=np.float32),
        "art_flies": art_flies,
        "stair_idxs": stair_idxs,
        "stair_u": stair_u,
        "tree_idxs": tree_idxs,
        "tree_y01": tree_y01,
        "star_phase": star_phase,
        "star_gate": star_gate,
        "trail": np.zeros((n, 3), dtype=np.float32),
        "ember": np.zeros((n, 3), dtype=np.float32),
        "rgb_buf": np.zeros((n, 3), dtype=np.float32),
        "scene_span": scene_span,
        "n_flies": n_flies,
        "homes": homes.astype(np.float32),
        "w": w,
        "w_row": w_row,
        "omega": (2.0 * np.pi / FLASH_PERIOD_S * rng.uniform(0.86, 1.14, n_flies)).astype(np.float32),
        "theta": rng.uniform(0.0, 2.0 * np.pi, n_flies).astype(np.float32),
        "drift_f": rng.uniform(0.10, 0.24, (n_flies, 3)).astype(np.float32),
        "drift_p": rng.uniform(0.0, 2.0 * np.pi, (n_flies, 3)).astype(np.float32),
        "tint": rng.uniform(0.0, 1.0, n_flies).astype(np.float32),
        "wake_u": rng.uniform(0.00, 0.08, n_flies).astype(np.float32),
        "sleep_u": rng.uniform(0.95, 1.00, n_flies).astype(np.float32),
        "rng": rng,
        "psi_prev": 0.0,
        "flash_count": 0,
        "events": [],
        "drops": [],
        "ripples": [],
        "r": 0.0,
        "psi": 0.0,
        "gate_smooth": 1.0,
        "last_t": None,
        "lat_arch_offset": lat_arch_offset,
        "lat_sc_a": lat_sc_a,
        "lat_sc_b": lat_sc_b,
        "lat_sw_a": lat_sw_a,
        "lat_sw_b": lat_sw_b,
        "lat_silk": lat_silk,
        "lat_gnd_exp": lat_gnd_exp,
        "lat_gnd_x": lat_gnd_x,
        "lat_az": lat_az,
        "lat_bough_a": lat_bough_a,
        "lat_bough_b": lat_bough_b,
        "lat_tone": lat_tone,
        "lat_y_lift": lat_y_lift,
        "lat_gar_base": lat_gar_base,
        "lat_bauble_a": lat_bauble_a,
        "lat_bauble_b": lat_bauble_b,
        "lat_crown": lat_crown,
        "lat_shimmer": lat_shimmer,
        "low_drop_atten": low_drop_atten,
    }


def _step_swarm(st: dict[str, Any], dt: float, k: float, noise: float, active: int) -> None:
    nf = st["n_flies"]
    if nf == 0 or dt <= 0.0:
        z = np.exp(1j * st["theta"][: max(1, active)].astype(np.float64)).mean()
        st["r"] = float(abs(z))
        st["psi"] = float(np.angle(z))
        return
    theta = st["theta"]
    rng = st["rng"]
    steps = max(1, int(np.ceil(dt / 0.04)))
    h = dt / steps
    for _ in range(steps):
        s, c = np.sin(theta), np.cos(theta)
        pull = (c * (st["w"] @ s) - s * (st["w"] @ c)) / st["w_row"]
        theta = theta + h * (st["omega"] + k * pull)
        theta = theta + noise * np.sqrt(h) * rng.standard_normal(nf).astype(np.float32)
    st["theta"] = np.mod(theta, 2.0 * np.pi).astype(np.float32)
    z = np.exp(1j * st["theta"][: max(1, active)].astype(np.float64)).mean()
    st["r"] = float(abs(z))
    st["psi"] = float(np.angle(z))


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render concentrated warm-gold synchronous fireflies below an organic Christmas canopy."""
    n = len(xyz)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if params.get("_float32") else np.uint8)

    pts = np.asarray(xyz, dtype=np.float32)
    key = _topo_key(pts, ctx)
    local_state: dict[str, Any] = ctx.state if ctx is not None else {}

    if local_state.get("topo_key") != key or "theta" not in local_state:
        local_state.clear()
        local_state.update(_build_topology(pts, ctx, key))

    st = local_state
    last_t = st.get("last_t")
    time_jumped = last_t is not None and (t < last_t - 1e-6 or abs(t - last_t) > 1.5)
    if time_jumped:
        st["trail"].fill(0.0)
        st["ember"].fill(0.0)
        st["events"].clear()
        st["drops"].clear()
        st["ripples"].clear()
        dt = 0.0
    else:
        dt = float(np.clip(getattr(ctx, "dt", 0.026) if ctx is not None else 0.026, 0.0, 0.10))
        if last_t is None:
            dt = 0.0
    st["last_t"] = float(t)

    swarm = float(np.clip(params.get("swarm", DEFAULTS["swarm"]), 0.0, 1.0))
    sync = float(np.clip(params.get("sync", DEFAULTS["sync"]), 0.0, 1.0))
    canopy_amt = float(np.clip(params.get("canopy", DEFAULTS["canopy"]), 0.0, 1.0))
    canopy_height = float(np.clip(params.get("canopy_height", DEFAULTS["canopy_height"]), 0.0, 1.0))
    u = float(math.fmod(float(t) / CYCLE_S + float(params.get("cycle_offset", 0.0)), 1.0))
    if u < 0.0:
        u += 1.0

    ph_sway = np.float32(_phase(t, 0.22))
    ph_wave = np.float32(_phase(t, 0.36))
    ph_sw_a = np.float32(_phase(t, 0.65))
    ph_silk = np.float32(_phase(t, 0.90))
    ph_garland = np.float32(_phase(t, 0.14))
    ph_star = np.float32(_phase(t, 0.62))
    ph_epoch = np.float32(_phase(t, 0.024))
    ph_chap = np.float32(_phase(t, 2.0 * math.pi / CHAPTER_CYCLE_S))

    ruby_mood = float(0.5 + 0.5 * math.sin(float(ph_chap)))
    meadow_mood = float(0.5 + 0.5 * math.cos(float(ph_chap) * 0.7))

    nf = st["n_flies"]
    active = max(1, min(nf, int(round(nf * (0.48 + 0.52 * swarm)))))
    k, noise = _coupling_schedule(u, sync)
    _step_swarm(st, dt, k, noise, active)
    r = st["r"]
    lock = float(_smoothstep(0.60, 0.89, r))

    psi = st["psi"]
    if not time_jumped and st["psi_prev"] < 0.0 <= psi and psi - st["psi_prev"] < np.pi:
        st["flash_count"] += 1
        phase_in_burst = st["flash_count"] % BURST_LEN
        if lock > 0.5 and phase_in_burst == 0:
            st["events"] = (st["events"] + [float(t)])[-MAX_EVENTS:]
        if phase_in_burst == BURST_ON + 1:
            st["leader"] = int(st["rng"].integers(len(st["leaders"])))
    st["psi_prev"] = psi

    burst_on = 1.0 if (st["flash_count"] % BURST_LEN) < BURST_ON else 0.0
    target_gate = 1.0 - lock * (1.0 - burst_on)
    if dt > 0.0 and not time_jumped:
        st["gate_smooth"] += min(1.0, dt / 0.24) * (target_gate - st["gate_smooth"])
    else:
        st["gate_smooth"] = target_gate
    gate = st["gate_smooth"]

    y01 = st["y01"]
    span = st["scene_span"]
    rgb = st["rgb_buf"]
    rgb.fill(0.0)

    # ── 1. Arched, Undulating 3D Canopy Boundary ───────────────────────────────────────────
    y_cut = np.float32(0.72 - 0.50 * canopy_height)
    scallop = (
        np.float32(0.14) * np.sin(st["lat_sc_a"] + ph_sway)
        + np.float32(0.09) * np.cos(st["lat_sc_b"] - ph_sway * np.float32(0.6))
    )
    edge_coord = y01 - (y_cut + st["lat_arch_offset"] + scallop)
    canopy_w = (_smoothstep(-0.07, 0.09, edge_coord) * np.float32(canopy_amt)).astype(np.float32)

    # ── 2. Sculpted Dark Midnight Meadow (Computed on Below-Canopy Points Only for Speed) ──
    below_idx = np.flatnonzero(canopy_w < 0.995)
    if len(below_idx):
        sw_a = np.sin(st["lat_sw_a"][below_idx] - ph_sw_a)
        sw_b = np.sin(st["lat_sw_b"][below_idx] - ph_wave)
        fil = np.float32(1.0) / (np.float32(1.0) + np.float32(6.0) * (sw_a + sw_b) ** 2)
        silk = np.where(st["canopy"][below_idx], np.float32(0.5) + np.float32(0.5) * np.sin(st["lat_silk"][below_idx] - ph_silk), np.float32(0.5))
        rib = _smoothstep(0.26, 0.66, fil * (np.float32(0.55) + np.float32(0.70) * silk))

        az = np.float32(0.58) + np.float32(0.42) * np.sin(st["lat_az"][below_idx] - ph_wave * np.float32(1.2))
        gnd = st["lat_gnd_exp"][below_idx] * (np.float32(0.38) + np.float32(0.62) * az)
        ring_fl = np.where(st["ring"][below_idx], np.float32(0.55) * az, np.float32(0.0))

        frost_gain = np.float32(0.45 + 0.35 * meadow_mood)
        below_scale = np.float32(1.0) - canopy_w[below_idx]
        m_mask = below_scale * np.clip(rib * np.float32(0.48) + np.maximum(gnd, ring_fl) * frost_gain, 0.0, 1.0)
        m_rib_col = _C_WINTER_INDIGO[None, :] * np.float32(0.42) + _C_FROST_RIB[None, :] * (rib * np.float32(0.32) + np.maximum(gnd, ring_fl) * np.float32(0.28))[:, None]
        rgb[below_idx] = m_mask[:, None] * m_rib_col

    # ── 3. Concentrated, Lower-Green Honey-Gold Synchronous Fireflies ──────────────────────
    leader = st["leaders"][st["leader"]]
    sweep = lock * 2.0 * np.pi * 0.40 * np.linalg.norm(st["homes"] - leader[None, :], axis=1) / span
    theta_r = st["theta"] - sweep.astype(np.float32)
    alive = _smoothstep(0.0, 0.02, u - st["wake_u"]) * (1.0 - _smoothstep(0.0, 0.02, u - st["sleep_u"]))
    pulse = np.maximum(
        _flash_pulse(theta_r) * alive * gate,
        np.float32(0.09) * alive * (st["tint"] > 0.62).astype(np.float32),
    )
    pulse[active:] = 0.0

    fly_light = np.zeros((n, 3), dtype=np.float32)
    lit = np.flatnonzero(pulse > 0.02)
    if len(lit):
        p_frac = np.mod(theta_r[lit], 2.0 * np.pi) / (2.0 * np.pi)
        drift_ph = _phase_vec(t, st["drift_f"][lit], st["drift_p"][lit])
        drift = np.float32(0.075) * np.sin(drift_ph)
        drift[:, 1] += np.float32(0.20) * np.minimum(p_frac, np.float32(0.20))
        flies = st["homes"][lit] + drift
        rows = st["fly_rows"]
        fp = pts[rows]
        d2 = st["pts_sq"][rows][:, None] + (flies**2).sum(axis=1)[None, :] - 2.0 * (fp @ flies.T)
        glow = np.exp(-np.maximum(d2, 0.0) * st["inv_2s2"][rows][:, None]).astype(np.float32)
        glow = glow * (np.float32(0.72) + np.float32(0.28) * glow)
        warm = np.clip(0.22 + 0.54 * r * r + 0.24 * st["tint"][lit], 0.0, 1.0)
        fly_col = _C_FIREFLY_BODY[None, :] * (1.0 - warm[:, None]) + _C_FIREFLY_WARM[None, :] * warm[:, None]
        fly_gain = np.float32(1.42 + 0.68 * swarm)
        # Soft shoulder cap before blending prevents multi-fly overlap jumps in 1 frame
        raw_fly = glow @ (fly_col * pulse[lit][:, None] * fly_gain)
        fly_light[rows] = np.minimum(raw_fly, np.float32(1.45))

    art = st["art_idxs"]
    if len(art) and len(st["art_flies"]):
        af = st["art_flies"]
        pos = 0.5 + 0.46 * np.sin(_phase(t, 0.22) + 1.8 * np.arange(len(af)))
        beads = np.exp(-(((st["art_u"][:, None] - pos[None, :]) / 0.016) ** 2))
        art_col = _C_FIREFLY_BODY * (1.0 - 0.6 * r) + _C_FIREFLY_WARM * (0.6 * r)
        fly_light[art] = (beads @ pulse[af])[:, None] * art_col[None, :] * np.float32(0.80)

    # Velvety rise/decay phosphor envelope guarantees liquid frame-to-frame motion (temporal_p99 <= 12/255)
    if dt > 0.0 and not time_jumped:
        decay = np.float32(np.exp(-dt / (0.24 + 0.36 * lock)))
        attack = np.float32(min(1.0, dt / 0.19))
        prev_trail = st["trail"]
        up = prev_trail + attack * (fly_light - prev_trail)
        trail = np.maximum(prev_trail * decay, np.minimum(fly_light, up))
    else:
        trail = fly_light
    st["trail"] = trail

    ember = np.maximum(st["ember"] * np.float32(np.exp(-dt / 1.5)), trail * (0.20 * lock)) if dt > 0.0 else trail * (0.20 * lock)
    st["ember"] = ember

    # Only operate on lit firefly rows instead of copying full (N, 3) array
    lit_rows = np.flatnonzero(trail.max(axis=1) > 0.005)
    if len(lit_rows):
        tr_r = trail[lit_rows]
        em_r = ember[lit_rows]
        fm = tr_r.max(axis=1)
        focc = np.clip(fm * np.float32(1.25), 0.0, 1.0)[:, None]
        core = np.clip((fm - 0.48) / 0.46, 0.0, 1.0)
        ff = tr_r + em_r + _C_FIREFLY_CORE[None, :] * (core * np.float32(0.75))[:, None]
        bias = np.float32(1.0) - np.float32(0.35) * canopy_w[lit_rows, None]
        rgb[lit_rows] = rgb[lit_rows] * (np.float32(1.0) - np.float32(0.88) * focc) + ff * bias

    # ── 4. Christmas Canopy Layer (Computed on Canopy Points Only for Speed) ───────────────
    c_idx = np.flatnonzero(canopy_w > 0.01) if canopy_amt > 0.01 else np.zeros(0, dtype=np.int64)
    if len(c_idx):
        bough_wave = (
            np.float32(0.50) * np.sin(st["lat_bough_a"][c_idx] + ph_sway)
            + np.float32(0.50) * np.cos(st["lat_bough_b"][c_idx] - ph_garland)
        )
        pine_lobe = _smoothstep(-0.32, 0.25, bough_wave)
        pine_tone = np.clip(0.5 + 0.5 * np.sin(st["lat_tone"][c_idx] + ph_epoch), 0.0, 1.0)
        pine_rim = _smoothstep(0.54, 0.90, pine_tone * pine_lobe)
        pine_col = _C_PINE_DEEP[None, :] * (1.0 - pine_tone[:, None]) + _C_PINE_BRIGHT[None, :] * pine_tone[:, None]
        pine_col = pine_col * (1.0 - 0.38 * pine_rim[:, None]) + _C_PINE_MOSS[None, :] * (0.50 * pine_rim[:, None])
        pine_rgb = pine_col * (pine_lobe * st["lat_y_lift"][c_idx])[:, None]

        garland_diag = np.sin(
            st["lat_gar_base"][c_idx]
            + ph_garland * np.float32(1.4)
            + np.float32(1.0) * np.sin(ph_epoch + st["zn"][c_idx] * np.float32(2.2))
        )
        baubles = (
            np.cos(st["lat_bauble_a"][c_idx] + ph_epoch * np.float32(1.2))
            * np.sin(st["lat_bauble_b"][c_idx] - ph_garland)
        )
        ruby_thresh = np.float32(0.68 - 0.14 * ruby_mood)
        ruby_raw = np.maximum(
            _smoothstep(ruby_thresh, ruby_thresh + np.float32(0.14), garland_diag),
            _smoothstep(np.float32(0.55), np.float32(0.71), baubles),
        )
        ruby_alpha = _smoothstep(0.05, 0.18, ruby_raw)
        ruby_hot = _smoothstep(0.30, 0.88, ruby_raw)
        ruby_col = _C_RUBY_DEEP[None, :] * (1.0 - ruby_hot[:, None]) + _C_RUBY_BRIGHT[None, :] * ruby_hot[:, None]

        canopy_rgb = pine_rgb * (np.float32(1.0) - ruby_alpha[:, None]) + ruby_col * (ruby_alpha * np.float32(1.24))[:, None]

        candle_crest = st["lat_crown"][c_idx] * _smoothstep(0.22, 0.82, pine_lobe) * np.float32(0.65)
        star_pulse = np.clip(np.sin(st["star_phase"][c_idx] + ph_star + ph_epoch * np.float32(1.6)), 0.0, 1.0)
        star_a = st["star_gate"][c_idx] * (star_pulse * star_pulse) * np.float32(0.95)
        gold_glint = np.clip(star_a + candle_crest, 0.0, 1.0)
        canopy_rgb = (
            canopy_rgb * (np.float32(1.0) - np.float32(0.78) * gold_glint[:, None])
            + _C_STARLIGHT[None, :] * (gold_glint * np.float32(1.36))[:, None]
        )

        c_occ = _smoothstep(0.22, 0.56, canopy_w[c_idx])[:, None]
        m_sup = np.clip(np.float32(1.0) - np.float32(1.35) * c_occ, 0.0, 1.0)
        rgb[c_idx] = rgb[c_idx] * m_sup + canopy_rgb * c_occ

    # ── 5. Warm Candlelight Garland Hem (Masked to Canopy Seam Band) ──────────────────────
    hem_idx = np.flatnonzero(np.abs(edge_coord) < 0.12) if canopy_amt > 0.01 else np.zeros(0, dtype=np.int64)
    if len(hem_idx):
        hr = np.exp(-((edge_coord[hem_idx] / np.float32(0.048)) ** 2)).astype(np.float32) * np.float32(canopy_amt)
        shm = np.float32(0.62) + np.float32(0.38) * np.sin(st["lat_shimmer"][hem_idx] - ph_wave * np.float32(1.8))
        gar_a = np.clip(hr * (np.float32(0.75) * shm + np.float32(0.25) * np.float32(lock * burst_on)), 0.0, 1.0)
        gar_occ = _smoothstep(0.08, 0.42, gar_a)[:, None]
        rgb[hem_idx] = rgb[hem_idx] * (np.float32(1.0) - gar_occ) + _C_CANDLE_GOLD[None, :] * (gar_a * np.float32(1.36))[:, None]

    # ── 6. Synchronized Burst Shimmer Waves & Frost Dew Drops ──────────────────────────────
    st["events"] = [e for e in st["events"] if float(t) - e < 4.0 and float(t) >= e]
    if st["events"]:
        leader_dist = np.linalg.norm(pts - leader[None, :], axis=1)
        for e in st["events"]:
            age = float(t) - e
            env_age = _smoothstep(0.0, 0.24, age) * np.exp(-max(0.0, age - 0.24) / 1.2)
            if st["canopy"].any():
                cm = st["canopy"]
                front = age * 1.45
                s = st["drop_s"][cm]
                head = np.exp(-(((s - front) / 0.060) ** 2))
                rgb[cm] += _C_CANDLE_GOLD[None, :] * (head * 0.48 * env_age)[:, None]
            if st["ring"].any():
                ring_env = _smoothstep(0.0, 0.22, age) * np.exp(-max(0.0, age - 0.22) / 0.55)
                rgb[st["ring"]] += _C_CANDLE_GOLD[None, :] * np.float32(0.55 * ring_env)
            radius = age * 0.50 * span
            shell = np.exp(-(((leader_dist - radius) / (0.042 * span)) ** 2))
            rgb += _C_STARLIGHT[None, :] * (0.30 * shell * env_age)[:, None]

    if st["ring"].any() and lock > 0.0:
        hp = float(_flash_pulse(np.array([psi], dtype=np.float32))[0]) * lock * gate * 0.28
        rgb[st["ring"]] += _C_FIREFLY_BODY[None, :] * np.float32(hp)

    if st["num_drops"] and not time_jumped:
        rate = 0.35 + 2.2 * _smoothstep(0.80, 0.86, u) * (1.0 - _smoothstep(0.97, 1.0, u))
        rate *= 1.0 - 0.8 * lock
        rng = st["rng"]
        if len(st["drops"]) < MAX_DROPS and rng.random() < rate * dt:
            st["drops"].append((int(rng.integers(st["num_drops"])), float(t)))
        keep = []
        for di, t0 in st["drops"]:
            if t < t0:
                continue
            age_d = t - t0
            pos = 0.5 * 1.8 * age_d * age_d
            if pos >= 1.0:
                bx, bz = st["drop_xz"][di]
                st["ripples"] = (st["ripples"] + [(float(bx), float(bz), float(t))])[-MAX_RIPPLES:]
                continue
            keep.append((di, t0))
            sel = st["drop_id"] == di
            s = st["drop_s"][sel]
            fade_in = float(_smoothstep(0.0, 0.16, age_d))
            bead = np.exp(-(((s - pos) / 0.032) ** 2))
            rgb[sel] += _C_FROST_DEW[None, :] * (0.62 * fade_in * bead)[:, None]
        st["drops"] = keep

        st["ripples"] = [rp for rp in st["ripples"] if 0.0 <= float(t) - rp[2] < 2.2]
        if st["ripples"]:
            low = st["low_drop_atten"]
            for bx, bz, t0 in st["ripples"]:
                age = float(t) - t0
                fade_r = _smoothstep(0.0, 0.18, age) * np.exp(-max(0.0, age - 0.18) / 0.90)
                dist = np.sqrt((pts[:, 0] - bx) ** 2 + (pts[:, 2] - bz) ** 2)
                ring_band = np.exp(-(((dist - 0.80 * age) / 0.045) ** 2)) * fade_r
                rgb += _C_FROST_DEW[None, :] * (0.32 * ring_band * low)[:, None]

    # Hyper-dense protection + crisp jewel highlights (hits [10-24]% rim without blowing out)
    rgb *= st["dense_damp"][:, None]
    peak = rgb.max(axis=1, keepdims=True)
    rgb = rgb * np.where(peak > 1e-5, (peak / (1.0 + 0.16 * peak)) / np.maximum(peak, 1e-5), 1.0)
    rgb = np.clip(rgb * 1.44, 0.0, 1.0) * np.float32(255.0)
    return _finalize_rgb(rgb, params)
