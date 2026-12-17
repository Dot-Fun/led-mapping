"""Seraphim Cathedral — bespoke angelic 3D spatial shader for tree-evening.

Choreographed across every physical structure in the installation:
  - Bell Tent Sacred Halo Ring (AMMO15 Bus 1 tail): twin counter-rotating golden-ivory
    halo arcs pulsing softly and emitting expanding 3D spherical Blessing Waves.
  - 88 Hanging Weeping-Willow Light Curtains (PERL4, AMMO6, AMMO8, AMMO4): gossamer
    celestial silk aurora drapes + descending Seraph Feathers drifting down individual
    vertical strands with pearl-ivory tips, champagne-gold wakes, and teardrop blooms.
  - Courtyard Ground Perimeter & Entry Walkway (AMMO15 Bus 0 + Bus 1 frame): silky
    bi-directional champagne-gold & opal-blue ribbons framing the sanctuary.
  - Woven Hedgerow Wall (AMMO15 Bus 1 bush): midnight-sapphire foliage lit from within
    by breathing golden dewdrop clusters and crest shimmer.
  - Sculptural Art Space Ribbon (Tuirya Art Space): liquid golden-ivory & rose-pearl
    currents gliding smoothly along the vertical S-curve in resonance with the Halo.
  - Indoor Evergreen Tree (Stairs Bus 0): counter-rotating double-helix golden &
    moonlit-sapphire garland crowned with a breathing Star of Bethlehem beacon.
  - Stairway to Heaven (Stairs Bus 1): luminous alabaster & champagne-gold waves
    ascending toward the upper sanctuary apex.
  - Grand Angelic Wing Sweep: every ~21 s, twin symmetrical golden-ivory wings unfurl
    outward across the entire 3D canvas.
"""
from __future__ import annotations

from typing import Any

import numpy as np

NAME = "Seraphim Cathedral"
DESCRIPTION = (
    "Angelic sanctuary symphony choreographed for the Bell Tent halo, "
    "88 weeping-willow drapes, hedgerow, art-space ribbon, evergreen tree, and Stairway to Heaven."
)
DEFAULTS = {
    "speed": 1.0,
    "warmth": 0.62,
    "ethereal": 0.78,
    "feathers": 0.82,
    "shimmer": 0.58,
    "wing_sweep": 0.85,
}

# Canopy controllers whose draped strands form vertical hanging willow curtains
_CANOPY_TOKENS = ("perl4", "ammo6", "ammo8", "ammo4")

# Refined celestial RGB palette (jewel-toned linear anchors for rich WS2812B chroma)
_C_MIDNIGHT = np.array([0.010, 0.028, 0.160], dtype=np.float32)
_C_SAPPHIRE = np.array([0.060, 0.320, 1.000], dtype=np.float32)
_C_PERIWINKLE = np.array([0.440, 0.320, 1.000], dtype=np.float32)
_C_OPAL_AQUA = np.array([0.140, 0.920, 0.880], dtype=np.float32)
_C_ROSE_QUARTZ = np.array([1.000, 0.340, 0.620], dtype=np.float32)
_C_CHAMPAGNE = np.array([1.000, 0.700, 0.180], dtype=np.float32)
_C_SERAPH_IVORY = np.array([1.000, 0.920, 0.720], dtype=np.float32)
_C_STARLIGHT = np.array([0.960, 0.985, 1.000], dtype=np.float32)


def _smooth_1d(vals: np.ndarray, win: int = 7) -> np.ndarray:
    """Edge-padded boxcar smoother for isolating vertical drape extrema."""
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
    """Return alternating (index, 'peak'|'trough') landmarks separated by >= min_swing."""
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


def _norm_01(vals: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    """Percentile-safe normalization into [0, 1]."""
    if len(vals) == 0:
        return np.zeros(0, dtype=np.float32)
    lo = float(np.percentile(vals, lo_pct))
    hi = float(np.percentile(vals, hi_pct))
    if hi - lo < 1e-5:
        return np.full(len(vals), 0.5, dtype=np.float32)
    return np.clip((vals - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _mix(c0: np.ndarray, c1: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Linear color blend over last axis."""
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    return c0 * (1.0 - a) + c1 * a


def _build_scene_topology(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    """Classify tree-evening landmarks and initialize persistent particle fields."""
    n = len(xyz)
    scene_name = str(getattr(ctx, "scene_name", "") or "")
    masks_by_id: dict[str, np.ndarray] = getattr(ctx, "masks_by_id", {}) or {}
    controller_names: list[str] = getattr(ctx, "controller_names", []) or []
    led_indices: np.ndarray = np.asarray(
        getattr(ctx, "led_indices", np.arange(n, dtype=np.int32)), dtype=np.int32
    )
    bus_lengths: dict[str, list[int]] = getattr(ctx, "bus_lengths", {}) or {}

    drop_id = np.full(n, -1, dtype=np.int32)
    drop_s = np.zeros(n, dtype=np.float32)
    canopy_mask = np.zeros(n, dtype=bool)
    num_drops = 0
    drop_xz_list: list[tuple[float, float]] = []

    tent_ring_mask = np.zeros(n, dtype=bool)
    hedge_mask = np.zeros(n, dtype=bool)
    border_mask = np.zeros(n, dtype=bool)
    art_mask = np.zeros(n, dtype=bool)
    mini_tree_mask = np.zeros(n, dtype=bool)
    stair_mask = np.zeros(n, dtype=bool)

    for cid, c_mask in masks_by_id.items():
        idxs = np.flatnonzero(c_mask)
        if len(idxs) == 0:
            continue
        cname = controller_names[int(idxs[0])].lower() if int(idxs[0]) < len(controller_names) else ""
        c_lidx = led_indices[idxs]
        buses = bus_lengths.get(cid) or [int(c_lidx.max()) + 1]

        # 1. Hanging weeping-willow canopy drops (PERL4, AMMO6, AMMO8, AMMO4)
        if any(tok in cname for tok in _CANOPY_TOKENS) and len(idxs) >= 6:
            canopy_mask[idxs] = True
            bus_off = 0
            for blen in buses:
                b_end = bus_off + int(blen)
                local = idxs[(c_lidx >= bus_off) & (c_lidx < b_end)]
                bus_off = b_end
                if len(local) < 6:
                    continue
                order = np.argsort(led_indices[local])
                local = local[order]
                y_raw = xyz[local, 1].astype(np.float32)
                y_smooth = _smooth_1d(y_raw, win=7)
                span = float(np.percentile(y_smooth, 95) - np.percentile(y_smooth, 5))
                extrema = _find_prominent_extrema(y_smooth, min_swing=max(0.08, 0.18 * span))
                for k in range(len(extrema) - 1):
                    i0, _ = extrema[k]
                    i1, _ = extrema[k + 1]
                    if i1 - i0 < 4:
                        continue
                    seg_idxs = local[i0 : i1 + 1]
                    seg_y = y_raw[i0 : i1 + 1]
                    y_hi = float(np.percentile(seg_y, 96))
                    y_lo = float(np.percentile(seg_y, 4))
                    if y_hi - y_lo < 0.05:
                        continue
                    drop_id[seg_idxs] = num_drops
                    drop_s[seg_idxs] = np.clip((y_hi - seg_y) / (y_hi - y_lo), 0.0, 1.0)
                    drop_xz_list.append(
                        (float(np.median(xyz[seg_idxs, 0])), float(np.median(xyz[seg_idxs, 2])))
                    )
                    num_drops += 1

        # 2. AMMO15 Belle Tent (walkway border, hedgerow bush wall, courtyard perimeter, tent halo)
        elif "ammo15" in cname or "belle tent" in cname or "bell tent" in cname:
            b0 = int(buses[0]) if len(buses) >= 1 else 160
            b1 = int(buses[1]) if len(buses) >= 2 else max(0, int(c_lidx.max()) + 1 - b0)
            if len(buses) >= 2:
                # Bus 0: entry walkway border
                bus0_idxs = idxs[c_lidx < b0]
                border_mask[bus0_idxs] = True
                # Bus 1 relative offsets:
                #   [0..460) -> hedgerow (~460 LEDs)
                #   [460..635) -> courtyard ground perimeter (~175 LEDs)
                #   [635..end) -> circular Bell Tent halo ring (~115 LEDs)
                bus1_rel = c_lidx - b0
                bus1_mask = c_lidx >= b0
                hedge_cut = min(460, int(round(b1 * 0.613)))
                ring_start = max(hedge_cut + 20, b1 - max(40, int(round(b1 * 0.153))))
                if b1 >= 600:
                    hedge_cut = 460
                    ring_start = 635
                hedge_mask[idxs[bus1_mask & (bus1_rel < hedge_cut)]] = True
                border_mask[idxs[bus1_mask & (bus1_rel >= hedge_cut) & (bus1_rel < ring_start)]] = True
                tent_ring_mask[idxs[bus1_mask & (bus1_rel >= ring_start)]] = True
            else:
                border_mask[idxs] = True

        # 3. Sculptural Art Space S-curve ribbon (Tuirya Art Space)
        elif ("art space" in cname or "tuirya" in cname) and len(idxs) >= 20:
            art_mask[idxs] = True

        # 4. Indoor Evergreen Tree (Bus 0) & Stairway to Heaven (Bus 1)
        elif "stair" in cname:
            if len(buses) >= 2:
                b0 = int(buses[0])
                mini_tree_mask[idxs[c_lidx < b0]] = True
                stair_mask[idxs[c_lidx >= b0]] = True
            else:
                stair_mask[idxs] = True

    # Zone index arrays & local coordinates
    tent_idxs = np.flatnonzero(tent_ring_mask)
    if len(tent_idxs) > 0:
        ring_center = np.mean(xyz[tent_idxs], axis=0).astype(np.float32)
        ring_theta = np.arctan2(
            xyz[tent_idxs, 2] - ring_center[2], xyz[tent_idxs, 0] - ring_center[0]
        ).astype(np.float32)
    else:
        ring_center = np.array(
            [
                float(np.median(xyz[:, 0])),
                float(np.percentile(xyz[:, 1], 10)),
                float(np.percentile(xyz[:, 2], 15)),
            ],
            dtype=np.float32,
        )
        ring_theta = np.zeros(0, dtype=np.float32)

    hedge_idxs = np.flatnonzero(hedge_mask)
    if len(hedge_idxs) > 0:
        h_order = np.argsort(led_indices[hedge_idxs])
        hedge_idxs = hedge_idxs[h_order]
        hedge_u = np.linspace(0.0, 1.0, len(hedge_idxs), dtype=np.float32)
        hedge_y01 = _norm_01(xyz[hedge_idxs, 1], 4.0, 96.0)
    else:
        hedge_u = np.zeros(0, dtype=np.float32)
        hedge_y01 = np.zeros(0, dtype=np.float32)

    border_idxs = np.flatnonzero(border_mask)
    if len(border_idxs) > 0:
        b_order = np.argsort(led_indices[border_idxs])
        border_idxs = border_idxs[b_order]
        border_u = np.linspace(0.0, 1.0, len(border_idxs), dtype=np.float32)
    else:
        border_u = np.zeros(0, dtype=np.float32)

    art_idxs = np.flatnonzero(art_mask)
    if len(art_idxs) > 0:
        a_order = np.argsort(led_indices[art_idxs])
        art_idxs = art_idxs[a_order]
        art_u = np.linspace(0.0, 1.0, len(art_idxs), dtype=np.float32)
        art_y01 = _norm_01(xyz[art_idxs, 1], 2.0, 98.0)
    else:
        art_u = np.zeros(0, dtype=np.float32)
        art_y01 = np.zeros(0, dtype=np.float32)

    tree_idxs = np.flatnonzero(mini_tree_mask)
    if len(tree_idxs) > 0:
        t_center_xz = np.mean(xyz[tree_idxs][:, [0, 2]], axis=0).astype(np.float32)
        tree_y01 = _norm_01(xyz[tree_idxs, 1], 2.0, 98.0)
        tree_theta = np.arctan2(
            xyz[tree_idxs, 2] - t_center_xz[1], xyz[tree_idxs, 0] - t_center_xz[0]
        ).astype(np.float32)
    else:
        tree_y01 = np.zeros(0, dtype=np.float32)
        tree_theta = np.zeros(0, dtype=np.float32)

    stair_idxs = np.flatnonzero(stair_mask)
    if len(stair_idxs) > 0:
        stair_u = _norm_01(xyz[stair_idxs, 1], 1.0, 99.0)
    else:
        stair_u = np.zeros(0, dtype=np.float32)

    # Global 3D coordinates relative to sanctuary geometry
    canopy_idxs = np.flatnonzero(canopy_mask)
    if len(canopy_idxs) > 0:
        canopy_center = np.mean(xyz[canopy_idxs], axis=0).astype(np.float32)
        wing_half_span = max(0.35, float(np.percentile(np.abs(xyz[canopy_idxs, 0] - canopy_center[0]), 95)))
        y_lo = float(np.percentile(xyz[canopy_idxs, 1], 2))
        y_hi = float(np.percentile(xyz[canopy_idxs, 1], 98))
    else:
        canopy_center = np.mean(xyz, axis=0).astype(np.float32)
        wing_half_span = max(0.35, float(np.percentile(np.abs(xyz[:, 0] - canopy_center[0]), 95)))
        y_lo = float(np.percentile(xyz[:, 1], 2))
        y_hi = float(np.percentile(xyz[:, 1], 98))

    wing_abs_x = np.clip(np.abs(xyz[:, 0] - canopy_center[0]) / wing_half_span, 0.0, 1.8).astype(np.float32)
    y_span = max(0.25, y_hi - y_lo)
    world_y01 = np.clip((xyz[:, 1] - y_lo) / y_span, 0.0, 1.35).astype(np.float32)

    # Yard mask (outdoor focus for 3D ascending grace motes)
    outdoor_mask = ~(art_mask | mini_tree_mask | stair_mask)
    yard_idxs = np.flatnonzero(outdoor_mask)
    if len(yard_idxs) == 0:
        yard_idxs = np.arange(n, dtype=np.int32)
    yard_xyz = xyz[yard_idxs].astype(np.float32)

    # Distance from Bell Tent sacred halo origin (normalized so blessing wave crosses yard + indoor)
    diff_halo = xyz.astype(np.float32) - ring_center[None, :]
    scene_span = max(1.0, float(np.linalg.norm(np.ptp(xyz, axis=0))))
    r_scale = max(1.8, scene_span * 0.52)
    dist_from_halo = (np.linalg.norm(diff_halo, axis=1) / r_scale).astype(np.float32)

    # Deterministic RNG for feathers, motes, and diamond stardust
    rng = np.random.default_rng(7772026)

    # Seraph Feather particle state per vertical hanging drop
    valid_drops_mask = drop_id >= 0
    valid_idxs = np.flatnonzero(valid_drops_mask)
    valid_drops = drop_id[valid_idxs]
    valid_s = drop_s[valid_idxs]

    if num_drops > 0:
        f_active = np.zeros(num_drops, dtype=bool)
        f_pos = np.zeros(num_drops, dtype=np.float32)
        f_vel = rng.uniform(0.22, 0.38, size=num_drops).astype(np.float32)
        f_tail = rng.uniform(0.28, 0.46, size=num_drops).astype(np.float32)
        f_cool = rng.uniform(0.0, 2.8, size=num_drops).astype(np.float32)
        f_tint = rng.random(num_drops).astype(np.float32)
        init_on = rng.random(num_drops) < 0.32
        f_active[init_on] = True
        f_pos[init_on] = rng.uniform(0.02, 0.72, size=int(np.sum(init_on))).astype(np.float32)
        f_cool[init_on] = 0.0
        drop_xz = np.array(drop_xz_list, dtype=np.float32)
    else:
        f_active = np.zeros(0, dtype=bool)
        f_pos = np.zeros(0, dtype=np.float32)
        f_vel = np.zeros(0, dtype=np.float32)
        f_tail = np.zeros(0, dtype=np.float32)
        f_cool = np.zeros(0, dtype=np.float32)
        f_tint = np.zeros(0, dtype=np.float32)
        drop_xz = np.zeros((0, 2), dtype=np.float32)

    # 24 Ascending 3D Grace Motes floating slowly upward through the yard canopy & hedgerow
    num_motes = 24
    y_min_yard = float(np.percentile(yard_xyz[:, 1], 5))
    y_max_yard = float(np.percentile(yard_xyz[:, 1], 95))
    x_lo_y, x_hi_y = float(np.percentile(yard_xyz[:, 0], 10)), float(np.percentile(yard_xyz[:, 0], 90))
    z_lo_y, z_hi_y = float(np.percentile(yard_xyz[:, 2], 10)), float(np.percentile(yard_xyz[:, 2], 90))
    mote_x0 = rng.uniform(x_lo_y, x_hi_y, size=num_motes).astype(np.float32)
    mote_z0 = rng.uniform(z_lo_y, z_hi_y, size=num_motes).astype(np.float32)
    mote_y = rng.uniform(y_min_yard, y_max_yard, size=num_motes).astype(np.float32)
    mote_r = rng.uniform(0.08, 0.18, size=num_motes).astype(np.float32)
    mote_omega = rng.uniform(0.55, 1.35, size=num_motes).astype(np.float32) * rng.choice([-1.0, 1.0], size=num_motes)
    mote_vy = rng.uniform(0.09, 0.18, size=num_motes).astype(np.float32)
    mote_tint = rng.random(num_motes).astype(np.float32)
    mote_phase = rng.uniform(0.0, 2.0 * np.pi, size=num_motes).astype(np.float32)

    # Per-LED deterministic stardust oscillators
    star_freq = rng.uniform(0.75, 1.85, size=n).astype(np.float32)
    star_phase = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
    star_gate = (rng.random(n) < 0.36).astype(np.float32)  # sparse twinkling diamonds

    # Precomputed spatial swirl basis for silky curtain curtains
    x_norm = ((xyz[:, 0] - canopy_center[0]) / max(0.35, wing_half_span)).astype(np.float32)
    z_norm = ((xyz[:, 2] - canopy_center[2]) / max(0.35, wing_half_span)).astype(np.float32)

    return {
        "n": n,
        "scene_name": scene_name,
        "rng": rng,
        "num_drops": num_drops,
        "valid_idxs": valid_idxs,
        "valid_drops": valid_drops,
        "valid_s": valid_s,
        "drop_xz": drop_xz,
        "f_active": f_active,
        "f_pos": f_pos,
        "f_vel": f_vel,
        "f_tail": f_tail,
        "f_cool": f_cool,
        "f_tint": f_tint,
        "tent_idxs": tent_idxs,
        "ring_theta": ring_theta,
        "hedge_idxs": hedge_idxs,
        "hedge_u": hedge_u,
        "hedge_y01": hedge_y01,
        "border_idxs": border_idxs,
        "border_u": border_u,
        "art_idxs": art_idxs,
        "art_u": art_u,
        "art_y01": art_y01,
        "tree_idxs": tree_idxs,
        "tree_y01": tree_y01,
        "tree_theta": tree_theta,
        "stair_idxs": stair_idxs,
        "stair_u": stair_u,
        "yard_idxs": yard_idxs,
        "yard_xyz": yard_xyz,
        "y_min_yard": y_min_yard,
        "y_max_yard": y_max_yard,
        "mote_x0": mote_x0,
        "mote_z0": mote_z0,
        "mote_y": mote_y,
        "mote_r": mote_r,
        "mote_omega": mote_omega,
        "mote_vy": mote_vy,
        "mote_tint": mote_tint,
        "mote_phase": mote_phase,
        "dist_from_halo": dist_from_halo,
        "wing_abs_x": wing_abs_x,
        "world_y01": world_y01,
        "x_norm": x_norm,
        "z_norm": z_norm,
        "star_freq": star_freq,
        "star_phase": star_phase,
        "star_gate": star_gate,
    }


def _finalize_rgb(rgb_f32: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Return float32 [0..255] when dithering pipeline requests it, else uint8."""
    clipped = np.clip(rgb_f32, 0.0, 255.0)
    if params.get("_float32"):
        return clipped.astype(np.float32, copy=False)
    return np.rint(clipped).astype(np.uint8)


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any) -> np.ndarray:
    n = len(xyz)
    if n == 0:
        return np.zeros((0, 3), dtype=np.uint8 if not params.get("_float32") else np.float32)

    st = ctx.state
    scene_name = str(getattr(ctx, "scene_name", "") or "")
    if st.get("n") != n or st.get("scene_name") != scene_name or "dist_from_halo" not in st:
        st.clear()
        st.update(_build_scene_topology(xyz, ctx))

    warmth = float(np.clip(params.get("warmth", 0.62), 0.0, 1.0))
    ethereal = float(np.clip(params.get("ethereal", 0.78), 0.0, 1.0))
    feathers_amt = float(np.clip(params.get("feathers", 0.82), 0.0, 1.0))
    shimmer_amt = float(np.clip(params.get("shimmer", 0.58), 0.0, 1.0))
    wing_amt = float(np.clip(params.get("wing_sweep", 0.85), 0.0, 1.0))
    dt = float(np.clip(getattr(ctx, "dt", 0.033), 0.0, 0.20))

    # Slow celestial mood cycle (~48 s) gliding smoothly between Gilded Dawn, Celestial Opal, Sanctuary Grace
    mood_wave = 0.5 + 0.5 * np.sin(t * (2.0 * np.pi / 48.0))
    opal_wave = 0.5 + 0.5 * np.sin(t * (2.0 * np.pi / 31.0) + 1.3)
    warm_bias = float(np.clip(0.32 * mood_wave + 0.68 * warmth, 0.0, 1.0))

    x_n = st["x_norm"]
    z_n = st["z_norm"]
    y01 = st["world_y01"]

    # ── Pass 1: Gossamer Celestial Silk Aurora Curtains (all N LEDs) ─────────────────────────────
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, tide, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    # A sway runs up the folds before the second halo answers above them.
    sway = swell + (tide - swell) * y01
    w1 = np.sin(x_n * 2.15 + z_n * 1.45 - t * 0.42 - 0.8 * sway + 0.7 * np.sin(y01 * 2.8 + t * 0.25))
    w2 = np.cos(z_n * 2.55 - x_n * 1.25 + t * 0.31 + y01 * 2.2 + 0.56 * echo)
    w3 = np.sin((x_n + z_n) * 3.1 - y01 * 3.6 + t * 0.54 + 0.8 * treble)
    silk = np.clip(0.5 + 0.5 * (0.48 * w1 + 0.32 * w2 + 0.20 * w3), 0.0, 1.0)
    bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    silk_ribbon = silk ** (1.85 - 0.14 * mid)

    cool_shadow = _mix(_C_MIDNIGHT, _C_SAPPHIRE, 0.18 + 0.55 * silk_ribbon)
    cool_mid = _mix(_C_PERIWINKLE, _C_OPAL_AQUA, 0.35 + 0.60 * opal_wave * (0.5 + 0.5 * w2))
    warm_veil = _mix(_C_ROSE_QUARTZ, _C_CHAMPAGNE, 0.35 + 0.65 * warm_bias)
    aurora_tint = _mix(cool_mid, warm_veil, np.clip(0.18 + 0.65 * warm_bias * y01 + 0.18 * silk, 0.0, 1.0))

    # Crown warmth & deep twilight midnight velvet contrast
    crown_glow = np.exp(-(((np.clip(y01, 0.0, 1.2) - 0.88) / 0.34) ** 2)) * (0.35 + 0.65 * warm_bias)
    base_lum = (0.06 + 0.44 * silk_ribbon + 0.24 * crown_glow) * (0.28 + 0.72 * ethereal)
    rgb = cool_shadow * (0.32 + 0.26 * ethereal) + aurora_tint * base_lum[:, None]

    # ── Pass 2: Bell Tent Sacred Halo & Expanding 3D Blessing Waves ──────────────────────────────
    wave_period = 7.5
    wave_phase = (t % wave_period) / wave_period  # [0, 1)
    wave_r = wave_phase * 2.35
    dist_halo = st["dist_from_halo"]
    d_diff = dist_halo - wave_r

    # Sharp incandescent crest + trailing opalescent shimmer wake
    crest = np.exp(-((d_diff / (0.105 + 0.009 * bass + 0.07 * beat)) ** 2))
    wake = np.where((d_diff <= 0.0) & (d_diff > -0.58), np.exp(d_diff * 4.8), 0.0)
    wave_fade = np.maximum(0.0, np.sin(np.pi * np.clip(wave_phase / 0.94, 0.0, 1.0))) ** 0.55
    blessing_env = (crest * 0.95 + wake * 0.34) * wave_fade
    blessing_col = _mix(_C_CHAMPAGNE, _C_SERAPH_IVORY, np.clip(crest * 0.85, 0.0, 1.0))
    blessing_col = _mix(_C_ROSE_QUARTZ, blessing_col, np.clip(0.40 + 0.60 * crest + 0.30 * warm_bias, 0.0, 1.0))
    rgb += blessing_col * (blessing_env[:, None] * (0.45 + 0.40 * ethereal))

    tent_idxs = st["tent_idxs"]
    if len(tent_idxs) > 0:
        theta = st["ring_theta"]
        # Twin counter-rotating golden-ivory halo arcs + gentle breathing pulse
        arc1 = (0.5 + 0.5 * np.cos(2.0 * theta - t * 0.85 - 0.75 * beat)) ** 2.6
        arc2 = (0.5 + 0.5 * np.cos(3.0 * theta + t * 0.55 + 1.1 + 0.62 * echo)) ** 3.2
        launch_pulse = np.exp(-((wave_phase / 0.14) ** 2))
        halo_val = 0.26 + 0.62 * arc1 + 0.34 * arc2 + 0.55 * launch_pulse
        halo_col = _mix(_C_CHAMPAGNE, _C_SERAPH_IVORY, np.clip(0.38 * arc1 + 0.45 * launch_pulse, 0.0, 1.0))
        rgb[tent_idxs] = np.maximum(rgb[tent_idxs] * 0.35, halo_col * halo_val[:, None])

    # ── Pass 3: Descending Seraph Feathers on 88 Weeping-Willow Drops ────────────────────────────
    num_drops = st["num_drops"]
    if num_drops > 0 and feathers_amt > 0.01:
        f_active: np.ndarray = st["f_active"]
        f_pos: np.ndarray = st["f_pos"]
        f_vel: np.ndarray = st["f_vel"]
        f_tail: np.ndarray = st["f_tail"]
        f_cool: np.ndarray = st["f_cool"]
        f_tint: np.ndarray = st["f_tint"]
        rng: np.random.Generator = st["rng"]

        if np.any(f_active) and dt > 0.0:
            # Gentle gravity deceleration near bottom of the hanging curtain
            decel = np.clip(1.12 - 0.52 * f_pos[f_active], 0.38, 1.15)
            # The shared clock already accelerates on hits. Let the feathers coast.
            f_pos[f_active] += dt * f_vel[f_active] * decel / (1.0 + 0.55 * beat)
            done = f_active & (f_pos > 1.05 + f_tail)
            if np.any(done):
                n_done = int(np.sum(done))
                f_active[done] = False
                mean_wait = max(0.25, (1.18 - feathers_amt) * 3.8)
                f_cool[done] = rng.exponential(scale=mean_wait, size=n_done).astype(np.float32)

        waiting = ~f_active
        if np.any(waiting):
            f_cool[waiting] -= dt
            spawn = waiting & (f_cool <= 0.0)
            if np.any(spawn):
                n_sp = int(np.sum(spawn))
                f_active[spawn] = True
                f_pos[spawn] = -0.05
                f_vel[spawn] = rng.uniform(0.22, 0.40, size=n_sp).astype(np.float32)
                f_tail[spawn] = rng.uniform(0.28, 0.48, size=n_sp).astype(np.float32)
                f_tint[spawn] = rng.random(n_sp).astype(np.float32)

        v_idxs = st["valid_idxs"]
        v_drops = st["valid_drops"]
        v_s = st["valid_s"]
        d_on = f_active[v_drops]
        if np.any(d_on):
            d_head = f_pos[v_drops]
            d_tail = f_tail[v_drops]
            behind = d_head - v_s

            # Soft teardrop arrival bloom near the lower skirt (s ~ 0.78..0.94) before U-turn fades cleanly
            tip_glow = np.exp(-((behind / 0.042) ** 2))
            in_wake = (behind >= 0.0) & (behind <= d_tail * 1.8)
            wake_u = np.clip(behind / np.maximum(0.08, d_tail), 0.0, 2.0)
            wake_glow = np.where(in_wake, np.exp(-wake_u * 2.25), 0.0)
            skirt_fade = np.clip((0.96 - v_s) / 0.10, 0.0, 1.0)
            # Subtle warm pearl bloom just before dissolving at the bottom U-turn
            teardrop = np.exp(-(((v_s - 0.84) / 0.08) ** 2)) * np.exp(-(((d_head - 0.86) / 0.14) ** 2)) * 0.45

            f_int = np.where(d_on, (np.maximum(tip_glow * 1.15, wake_glow * 0.85) + teardrop) * skirt_fade, 0.0)
            f_int *= 0.35 + 0.72 * feathers_amt

            # Pearl-ivory tip -> champagne gold -> rose-quartz / opalescent periwinkle feather wake
            t_mix = f_tint[v_drops]
            wake_mid = _mix(_C_ROSE_QUARTZ, _C_OPAL_AQUA, (t_mix * 0.65)[:, None])
            wake_tail = _mix(_C_PERIWINKLE, _C_CHAMPAGNE, (warm_bias * 0.6 + 0.4 * (1.0 - t_mix))[:, None])
            f_col = _mix(wake_tail, wake_mid, np.exp(-np.maximum(behind, 0.0) / (d_tail * 0.55)))
            f_col = _mix(f_col, _C_CHAMPAGNE, np.exp(-np.maximum(behind, 0.0) / (d_tail * 0.25)))
            f_col = _mix(f_col, _C_SERAPH_IVORY, np.clip(tip_glow * 0.95 + teardrop * 0.85, 0.0, 1.0))

            rgb[v_idxs] += f_col * f_int[:, None]

    # ── Pass 4: 24 Ascending 3D Grace Motes (yard canopy & hedgerow) ─────────────────────────────
    yard_idxs = st["yard_idxs"]
    if len(yard_idxs) > 0:
        mote_y: np.ndarray = st["mote_y"]
        y_lo_y, y_hi_y = st["y_min_yard"], st["y_max_yard"]
        y_span_y = max(0.3, y_hi_y - y_lo_y)
        if dt > 0.0:
            mote_y += dt * st["mote_vy"] * (0.75 + 0.5 * ethereal)
            wrapped = mote_y > (y_hi_y + 0.12)
            if np.any(wrapped):
                mote_y[wrapped] = y_lo_y - 0.08

        m_phase = st["mote_phase"] + t * st["mote_omega"]
        mx = st["mote_x0"] + st["mote_r"] * np.cos(m_phase)
        mz = st["mote_z0"] + st["mote_r"] * np.sin(m_phase)
        m_pos = np.stack([mx, mote_y, mz], axis=1)  # (24, 3)

        # Height envelope so motes fade gently in at bottom and out at crown
        m_y01 = np.clip((mote_y - y_lo_y) / y_span_y, 0.0, 1.0)
        m_env = np.maximum(0.0, np.sin(np.pi * m_y01)) ** 0.75

        yard_xyz = st["yard_xyz"]
        diff = yard_xyz[:, None, :] - m_pos[None, :, :]  # (M, 24, 3)
        d2 = np.sum(diff * diff, axis=2)
        mote_glow = np.exp(-d2 / (0.14 * 0.14)) * m_env[None, :]  # (M, 24)

        m_cols = _mix(_C_CHAMPAGNE, _C_ROSE_QUARTZ, st["mote_tint"][:, None])
        m_cols = _mix(m_cols, _C_SERAPH_IVORY, 0.25)
        mote_rgb = mote_glow @ m_cols  # (M, 3)
        rgb[yard_idxs] += mote_rgb * (0.28 + 0.45 * ethereal)

    # ── Pass 5: Landmark-Specific Choreography ───────────────────────────────────────────────────
    # 5a. Courtyard Ground Perimeter & Entry Walkway
    border_idxs = st["border_idxs"]
    if len(border_idxs) > 0:
        bu = st["border_u"]
        rib1 = (0.5 + 0.5 * np.sin(bu * 6.0 * np.pi - t * 0.75)) ** 2.4
        rib2 = (0.5 + 0.5 * np.cos(bu * 4.0 * np.pi + t * 0.50)) ** 2.2
        b_col = _mix(_C_SAPPHIRE * 0.6 + _C_OPAL_AQUA * 0.4, _C_CHAMPAGNE, rib1 * (0.60 + 0.40 * warm_bias))
        b_col = _mix(b_col, _C_SERAPH_IVORY, (rib1 * rib2) ** 1.4)
        rgb[border_idxs] = rgb[border_idxs] * 0.45 + b_col * (0.24 + 0.66 * np.maximum(rib1, rib2 * 0.65))[:, None]

    # 5b. Hedgerow / Bush Wall (glowing golden dewdrops nestled in sapphire-opal foliage)
    hedge_idxs = st["hedge_idxs"]
    if len(hedge_idxs) > 0:
        hu = st["hedge_u"]
        hy = st["hedge_y01"]
        dew = (0.5 + 0.5 * np.sin(hu * 24.0 * np.pi + t * 0.65) * np.cos(hu * 15.0 * np.pi - t * 0.45)) ** 2.8
        crest_h = np.clip((hy - 0.30) / 0.70, 0.0, 1.0)
        h_base = _mix(_C_MIDNIGHT * 1.4, _C_OPAL_AQUA * 0.55 + _C_SAPPHIRE * 0.45, 0.28 + 0.62 * crest_h)
        h_dew = _mix(_C_CHAMPAGNE, _C_SERAPH_IVORY, crest_h * 0.55 + 0.25 * dew)
        rgb[hedge_idxs] = np.maximum(rgb[hedge_idxs] * 0.50, h_base * 0.50 + h_dew * (dew * 0.92)[:, None])

    # 5c. Sculptural Art Space Ribbon (liquid gold & rose-pearl current along S-curve)
    art_idxs = st["art_idxs"]
    if len(art_idxs) > 0:
        au = st["art_u"]
        ay = st["art_y01"]
        glide1 = (0.5 + 0.5 * np.sin(au * 4.5 * np.pi - t * 1.15)) ** 2.2
        glide2 = (0.5 + 0.5 * np.sin(au * 2.5 * np.pi + t * 0.72 + 1.4)) ** 1.8
        a_col = _mix(_C_PERIWINKLE, _C_ROSE_QUARTZ, glide2 * 0.85)
        a_col = _mix(a_col, _C_CHAMPAGNE, glide1 * (0.65 + 0.35 * warm_bias))
        a_col = _mix(a_col, _C_SERAPH_IVORY, (glide1 ** 2.0) * (0.35 + 0.45 * ay))
        rgb[art_idxs] = rgb[art_idxs] * 0.30 + a_col * (0.45 + 0.78 * np.maximum(glide1, glide2 * 0.70))[:, None]

    # 5d. Indoor Evergreen Tree (double-helix garland + Star of Bethlehem crown)
    tree_idxs = st["tree_idxs"]
    if len(tree_idxs) > 0:
        ty = st["tree_y01"]
        ttheta = st["tree_theta"]
        helix_g = (0.5 + 0.5 * np.cos(ttheta * 2.0 + ty * 11.0 - t * 1.35)) ** 3.2
        helix_s = (0.5 + 0.5 * np.cos(ttheta * 2.0 - ty * 9.0 + t * 0.95)) ** 3.0
        star_crown = np.clip((ty - 0.84) / 0.16, 0.0, 1.0) ** 1.6
        star_pulse = 0.75 + 0.25 * np.sin(t * 2.1)
        t_col = _C_MIDNIGHT * 1.4 + _C_SAPPHIRE * 0.20
        t_col = t_col + _C_CHAMPAGNE * (helix_g[:, None] * 0.98)
        t_col = t_col + _mix(_C_OPAL_AQUA, _C_ROSE_QUARTZ, 0.35 + 0.35 * warm_bias) * (helix_s[:, None] * 0.72)
        t_col = _mix(t_col, _C_STARLIGHT * 1.15, star_crown * star_pulse)
        rgb[tree_idxs] = np.maximum(rgb[tree_idxs] * 0.30, t_col)

    # 5e. Stairway to Heaven (luminous ascending steps climbing to upper apex)
    stair_idxs = st["stair_idxs"]
    if len(stair_idxs) > 0:
        su = st["stair_u"]
        ascend1 = (0.5 + 0.5 * np.sin(su * 5.0 * np.pi - t * 1.45)) ** 2.4
        ascend2 = (0.5 + 0.5 * np.sin(su * 2.5 * np.pi - t * 0.80 + 1.0)) ** 1.6
        summit = np.clip((su - 0.68) / 0.32, 0.0, 1.0) ** 1.6
        s_col = _mix(_C_PERIWINKLE * 0.6 + _C_SAPPHIRE * 0.4, _C_CHAMPAGNE, 0.42 + 0.58 * ascend2)
        s_col = _mix(s_col, _C_SERAPH_IVORY, np.clip(ascend1 * 0.72 + summit * 0.60, 0.0, 1.0))
        rgb[stair_idxs] = np.maximum(
            rgb[stair_idxs] * 0.32,
            s_col * (0.36 + 0.74 * np.maximum(ascend1, 0.60 * ascend2) + 0.24 * summit)[:, None],
        )

    # ── Pass 6: Grand Angelic Wing Sweep Crescendo (~21 s cycle) ────────────────────────────────
    if wing_amt > 0.01:
        wing_period = 21.0
        wing_t = t % wing_period
        if wing_t < 6.0:
            u = wing_t / 6.0  # [0, 1)
            envelope = float(max(0.0, np.sin(np.pi * u)) ** 1.25) * wing_amt
            wing_span_pos = u * 1.65
            wax = st["wing_abs_x"]
            # Feathered wing-arch profile: gentle upward lift as wings unfurl outward
            y_arch = 0.16 + 0.62 * np.sin(np.pi * np.clip(wax / 1.35, 0.0, 1.0))
            wing_band = np.exp(-(((wax - wing_span_pos) / 0.25) ** 2))
            arch_band = np.exp(-(((y01 - y_arch) / 0.34) ** 2))
            feather_ribs = 0.74 + 0.26 * np.cos(wax * 18.0 - u * 10.0)
            wing_glow = wing_band * (0.42 + 0.58 * arch_band) * feather_ribs * envelope
            wing_col = _mix(_C_CHAMPAGNE, _C_SERAPH_IVORY, np.clip(wing_band * 0.85, 0.0, 1.0))
            rgb += wing_col * (wing_glow[:, None] * 1.15)

    # ── Pass 7: Delicate Diamond Stardust + Chroma-Preserving Filmic Tone Map ────────────────────
    if shimmer_amt > 0.01:
        tw = 0.5 + 0.5 * np.sin(t * st["star_freq"] + st["star_phase"])
        tw2 = 0.5 + 0.5 * np.cos(t * (st["star_freq"] * 0.63) - st["star_phase"] * 1.7)
        spark = (tw ** 12.0) * (tw2 ** 6.0) * st["star_gate"] * (0.65 + 0.85 * shimmer_amt)
        rgb += _C_STARLIGHT * spark[:, None]

    # Saturation-preserving scalar luminance roll-off (never washes gold/sapphire out to grey!)
    rgb = np.maximum(rgb, 0.0)
    peak = np.max(rgb, axis=1, keepdims=True)
    mapped_peak = peak / (1.0 + 0.38 * peak)
    scale = np.where(peak > 1e-5, mapped_peak / np.maximum(peak, 1e-5), 1.0)
    rgb = rgb * scale

    rgb = np.power(np.clip(rgb, 0.0, 1.0), 1.15) * np.float32(255.0)
    return _finalize_rgb(rgb, params)
