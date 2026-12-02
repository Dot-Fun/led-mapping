"""Aetheria Symphony — 5-Act 3D volumetric light masterpiece for tree-evening.

Choreographed across every physical structure in the 3,944-LED scene:
  - Act I   (0.0-0.2) Kyoto Lantern Garden: 7 buoyant 3D sky lanterns drifting upward
    through dark velvet hanging willow curtains, molten-gold koi in the Bell Tent
    moon-pool, and falling sakura petals.
  - Act II  (0.2-0.4) Arctic Borealis Cathedral: twin undulating 3D aurora sheets with
    vertical picket-fence shimmer rays stratified in rose-magenta, aurora emerald,
    electric turquoise, and royal ultraviolet.
  - Act III (0.4-0.6) Celestial Orrery: twin 180-degree Fire-and-Ice 3D spiral galaxy
    arms spinning through the willow cathedral plus a synchronized relay comet shooting
    from the Bell Tent astrolabe along the river, Art Space, Evergreen Tree, and Stairs.
  - Act IV  (0.6-0.8) The Tree of Souls: breathing 3D spherical Lotus Domes launching
    from the Bell Tent moon-pool across the entire 3D amphitheater to ignite the
    Stairway Summit starburst, paired with pure jewel prism starfall.
  - Act V   (0.8-1.0) Aetheria Finale: liquid iridescent 3D opal wave + twin symmetrical
    Phoenix Wing arches unfurling across the willow cathedral before a starry exhale.
"""
from __future__ import annotations

from typing import Any

import numpy as np

NAME = "Aetheria Symphony"
DESCRIPTION = (
    "5-Act 3D volumetric light symphony uniting the Bell Tent moon-pool, "
    "87 hanging willow curtains, courtyard river, hedgerow, art-space sculpture, "
    "evergreen spire, and Stairway summit: Kyoto Sky Lanterns, Arctic Borealis Sheets, "
    "Twin Fire-and-Ice Galaxy, Tree of Souls Lotus Domes & Grand Opal Phoenix Finale."
)
DEFAULTS = {
    "speed": 1.0,
    "intensity": 0.90,
    "contrast": 0.80,
    "cascades": 0.82,
    "sparkle": 0.58,
    "act_offset": 0.0,
}

# Canopy controllers whose draped strands form vertical hanging willow curtains
_CANOPY_TOKENS = ("perl4", "ammo6", "ammo8", "ammo4")

# High-chroma linear RGB anchors (never blended across complementary opposites)
_C_OBSIDIAN = np.array([0.002, 0.005, 0.024], dtype=np.float32)
_C_GOLD = np.array([1.000, 0.840, 0.220], dtype=np.float32)
_C_TANGERINE = np.array([1.000, 0.280, 0.030], dtype=np.float32)
_C_SAKURA = np.array([1.000, 0.070, 0.380], dtype=np.float32)
_C_AURORA_ROSE = np.array([1.000, 0.040, 0.480], dtype=np.float32)
_C_AURORA_EMERALD = np.array([0.020, 1.000, 0.460], dtype=np.float32)
_C_AURORA_CYAN = np.array([0.000, 0.940, 1.000], dtype=np.float32)
_C_AURORA_VIOLET = np.array([0.460, 0.050, 1.000], dtype=np.float32)
_C_ICE_BLUE = np.array([0.030, 0.320, 1.000], dtype=np.float32)
_C_ICE_CYAN = np.array([0.000, 0.960, 1.000], dtype=np.float32)
_C_FIRE_MAGENTA = np.array([1.000, 0.050, 0.420], dtype=np.float32)
_C_FIRE_GOLD = np.array([1.000, 0.640, 0.030], dtype=np.float32)
_C_PEARL = np.array([0.960, 0.985, 1.000], dtype=np.float32)


def _hsv_rgb(h: np.ndarray | float, s: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
    """Vectorized float32 HSV [0,1] -> linear RGB [0,1] of shape (N, 3)."""
    h_arr = np.mod(np.asarray(h, dtype=np.float32), 1.0)
    s_arr = np.clip(np.asarray(s, dtype=np.float32), 0.0, 1.0)
    v_arr = np.maximum(np.asarray(v, dtype=np.float32), 0.0)
    h6 = h_arr * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v_arr * (1.0 - s_arr)
    q = v_arr * (1.0 - f * s_arr)
    t = v_arr * (1.0 - (1.0 - f) * s_arr)
    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v_arr, q, p, p, t, v_arr])
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [t, v_arr, v_arr, q, p, p])
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, t, v_arr, v_arr, q])
    return np.stack([r, g, b], axis=-1).astype(np.float32, copy=False)


def _mix(c0: np.ndarray, c1: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Linear color blend over last axis."""
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    return c0 * (1.0 - a) + c1 * a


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


def _act_weights(sym_u: float) -> tuple[float, float, float, float, float]:
    """Compute smooth 5-Act weights over [0, 1) with ~2.6 s cosine crossfades."""
    fade = 0.024
    centers = (0.10, 0.30, 0.50, 0.70, 0.90)
    raw = []
    for c in centers:
        d = abs(((sym_u - c + 0.5) % 1.0) - 0.5)
        if d <= 0.10 - fade:
            raw.append(1.0)
        elif d >= 0.10 + fade:
            raw.append(0.0)
        else:
            u = (d - (0.10 - fade)) / (2.0 * fade)
            raw.append(0.5 * (1.0 + float(np.cos(np.pi * u))))
    s = max(1e-5, sum(raw))
    return tuple(v / s for v in raw)  # type: ignore[return-value]


def _build_scene_topology(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    """Classify tree-evening landmarks and initialize persistent particle pools."""
    n = len(xyz)
    scene_name = str(getattr(ctx, "scene_name", "") or "")
    masks_by_id: dict[str, np.ndarray] = getattr(ctx, "masks_by_id", {}) or {}
    controller_ids: list[str] = getattr(ctx, "controller_ids", []) or []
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

    ring_mask = np.zeros(n, dtype=bool)
    hedge_mask = np.zeros(n, dtype=bool)
    walkway_mask = np.zeros(n, dtype=bool)
    perimeter_mask = np.zeros(n, dtype=bool)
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
                local = local[np.argsort(led_indices[local])]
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

        # 2. AMMO15 Belle Tent (walkway, hedgerow, courtyard perimeter, moon-pool ring)
        elif "ammo15" in cname or "belle tent" in cname or "bell tent" in cname:
            b0 = int(buses[0]) if len(buses) >= 1 else 160
            b1 = int(buses[1]) if len(buses) >= 2 else max(0, int(c_lidx.max()) + 1 - b0)
            if len(buses) >= 2:
                walkway_mask[idxs[c_lidx < b0]] = True
                bus1_rel = c_lidx - b0
                bus1_mask = c_lidx >= b0
                hedge_cut = min(460, int(round(b1 * 0.613)))
                ring_start = max(hedge_cut + 20, b1 - max(40, int(round(b1 * 0.153))))
                if b1 >= 600:
                    hedge_cut = 460
                    ring_start = 635
                hedge_mask[idxs[bus1_mask & (bus1_rel < hedge_cut)]] = True
                perimeter_mask[idxs[bus1_mask & (bus1_rel >= hedge_cut) & (bus1_rel < ring_start)]] = True
                ring_mask[idxs[bus1_mask & (bus1_rel >= ring_start)]] = True
            else:
                perimeter_mask[idxs] = True

        # 3. Tuirya Art Space S-curve threshold sculpture
        elif ("art space" in cname or "tuirya" in cname) and len(idxs) >= 20:
            art_mask[idxs] = True

        # 4. Indoor Evergreen Spire (Bus 0) & Stairway Summit (Bus 1)
        elif "stair" in cname:
            if len(buses) >= 2:
                b0 = int(buses[0])
                mini_tree_mask[idxs[c_lidx < b0]] = True
                stair_mask[idxs[c_lidx >= b0]] = True
            else:
                stair_mask[idxs] = True

    # Bell Tent Moon-Pool
    ring_idxs = np.flatnonzero(ring_mask)
    if len(ring_idxs) > 0:
        ring_center = np.mean(xyz[ring_idxs], axis=0).astype(np.float32)
        ring_theta = np.arctan2(
            xyz[ring_idxs, 2] - ring_center[2], xyz[ring_idxs, 0] - ring_center[0]
        ).astype(np.float32)
    else:
        ring_center = np.array(
            [
                float(np.percentile(xyz[:, 0], 25)),
                float(np.percentile(xyz[:, 1], 10)),
                float(np.percentile(xyz[:, 2], 10)),
            ],
            dtype=np.float32,
        )
        ring_theta = np.zeros(0, dtype=np.float32)

    # Courtyard Perimeter River (east border from Moon-Pool -> entry walkway)
    perim_idxs = np.flatnonzero(perimeter_mask)
    if len(perim_idxs) > 0:
        perim_idxs = perim_idxs[np.argsort(led_indices[perim_idxs])[::-1]]
    walk_idxs = np.flatnonzero(walkway_mask)
    if len(walk_idxs) > 0:
        walk_idxs = walk_idxs[np.argsort(led_indices[walk_idxs])]
    river_idxs = np.concatenate([perim_idxs, walk_idxs]).astype(np.int32)
    river_u = np.linspace(0.0, 1.0, len(river_idxs), dtype=np.float32) if len(river_idxs) > 0 else np.zeros(0, dtype=np.float32)

    # Hedgerow Reef
    hedge_idxs = np.flatnonzero(hedge_mask)
    if len(hedge_idxs) > 0:
        hedge_idxs = hedge_idxs[np.argsort(led_indices[hedge_idxs])]
        hedge_u = np.linspace(0.0, 1.0, len(hedge_idxs), dtype=np.float32)
        hedge_y01 = _norm_01(xyz[hedge_idxs, 1], 4.0, 96.0)
        hedge_z01 = _norm_01(xyz[hedge_idxs, 2], 4.0, 96.0)
    else:
        hedge_u = np.zeros(0, dtype=np.float32)
        hedge_y01 = np.zeros(0, dtype=np.float32)
        hedge_z01 = np.zeros(0, dtype=np.float32)

    # Tuirya Art Space
    art_idxs = np.flatnonzero(art_mask)
    if len(art_idxs) > 0:
        art_idxs = art_idxs[np.argsort(led_indices[art_idxs])]
        art_u = np.linspace(0.0, 1.0, len(art_idxs), dtype=np.float32)
        art_y01 = _norm_01(xyz[art_idxs, 1], 2.0, 98.0)
    else:
        art_u = np.zeros(0, dtype=np.float32)
        art_y01 = np.zeros(0, dtype=np.float32)

    # Indoor Evergreen Spire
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

    # Stairway Summit
    stair_idxs = np.flatnonzero(stair_mask)
    if len(stair_idxs) > 0:
        stair_u = _norm_01(xyz[stair_idxs, 1], 1.0, 99.0)
        top_local = int(np.argmax(xyz[stair_idxs, 1]))
        summit_pt = xyz[stair_idxs[top_local]].astype(np.float32)
    else:
        stair_u = np.zeros(0, dtype=np.float32)
        summit_pt = np.array(
            [
                float(np.percentile(xyz[:, 0], 65)),
                float(np.percentile(xyz[:, 1], 98)),
                float(np.percentile(xyz[:, 2], 98)),
            ],
            dtype=np.float32,
        )

    # Canopy & global 3D coordinate frames
    canopy_idxs = np.flatnonzero(canopy_mask)
    ref_xyz = xyz[canopy_idxs] if len(canopy_idxs) > 0 else xyz
    canopy_center = np.mean(ref_xyz, axis=0).astype(np.float32)
    half_x = max(0.35, float(np.percentile(np.abs(ref_xyz[:, 0] - canopy_center[0]), 95)))
    half_z = max(0.35, float(np.percentile(np.abs(ref_xyz[:, 2] - canopy_center[2]), 95)))
    half_xz = max(half_x, half_z)
    y_lo = float(np.percentile(ref_xyz[:, 1], 2))
    y_hi = float(np.percentile(ref_xyz[:, 1], 98))
    y_span = max(0.25, y_hi - y_lo)

    x_norm = ((xyz[:, 0] - canopy_center[0]) / half_xz).astype(np.float32)
    z_norm = ((xyz[:, 2] - canopy_center[2]) / half_xz).astype(np.float32)
    world_y01 = np.clip((xyz[:, 1] - y_lo) / y_span, -0.15, 1.45).astype(np.float32)
    wing_abs_x = np.clip(np.abs(xyz[:, 0] - canopy_center[0]) / half_x, 0.0, 1.8).astype(np.float32)

    r_can = np.sqrt(x_norm * x_norm + z_norm * z_norm).astype(np.float32)
    theta_can = np.arctan2(z_norm, x_norm).astype(np.float32)

    # Distance from Bell Tent Moon-Pool normalized to Stairway Summit
    spine_vec = summit_pt - ring_center
    spine_len = float(np.linalg.norm(spine_vec))
    diff_pool = xyz.astype(np.float32) - ring_center[None, :]
    if spine_len < 1e-4:
        scene_span = max(0.5, float(np.linalg.norm(np.ptp(xyz, axis=0))))
        dist_pool = (np.linalg.norm(diff_pool, axis=1) / scene_span).astype(np.float32)
        journey_u = _norm_01(xyz[:, 2], 1.0, 99.0)
    else:
        dist_pool = (np.linalg.norm(diff_pool, axis=1) / spine_len).astype(np.float32)
        proj_u = (diff_pool @ spine_vec) / (spine_len * spine_len)
        journey_u = _norm_01(0.65 * proj_u + 0.35 * dist_pool, 1.0, 99.0)

    # Outdoor yard subset for 3D Sky Lanterns
    outdoor_mask = ~(art_mask | mini_tree_mask | stair_mask)
    yard_idxs = np.flatnonzero(outdoor_mask)
    if len(yard_idxs) == 0:
        yard_idxs = np.arange(n, dtype=np.int32)
    yard_xyz = xyz[yard_idxs].astype(np.float32)

    if num_drops > 0:
        drop_xz = np.array(drop_xz_list, dtype=np.float32)
        drop_az = np.arctan2(
            drop_xz[:, 1] - canopy_center[2], drop_xz[:, 0] - canopy_center[0]
        ).astype(np.float32)
    else:
        drop_az = np.zeros(0, dtype=np.float32)

    rng = np.random.default_rng(20261202)

    # Willow droplets & rising firefly wisps
    valid_idxs = np.flatnonzero(drop_id >= 0)
    valid_drops = drop_id[valid_idxs]
    valid_s = drop_s[valid_idxs]

    if num_drops > 0:
        p_active = np.zeros(num_drops, dtype=bool)
        p_pos = np.zeros(num_drops, dtype=np.float32)
        p_vel = rng.uniform(0.26, 0.44, size=num_drops).astype(np.float32)
        p_tail = rng.uniform(0.24, 0.42, size=num_drops).astype(np.float32)
        p_cool = rng.uniform(0.0, 2.2, size=num_drops).astype(np.float32)
        p_hue = rng.random(num_drops).astype(np.float32)
        init_p = rng.random(num_drops) < 0.36
        p_active[init_p] = True
        p_pos[init_p] = rng.uniform(0.02, 0.72, size=int(np.sum(init_p))).astype(np.float32)
        p_cool[init_p] = 0.0

        w_active = np.zeros(num_drops, dtype=bool)
        w_pos = np.zeros(num_drops, dtype=np.float32)
        w_vel = rng.uniform(0.15, 0.27, size=num_drops).astype(np.float32)
        w_cool = rng.uniform(0.4, 4.5, size=num_drops).astype(np.float32)
        init_w = rng.random(num_drops) < 0.16
        w_active[init_w] = True
        w_pos[init_w] = rng.uniform(0.18, 0.82, size=int(np.sum(init_w))).astype(np.float32)
        w_cool[init_w] = 0.0
    else:
        p_active = np.zeros(0, dtype=bool)
        p_pos = np.zeros(0, dtype=np.float32)
        p_vel = np.zeros(0, dtype=np.float32)
        p_tail = np.zeros(0, dtype=np.float32)
        p_cool = np.zeros(0, dtype=np.float32)
        p_hue = np.zeros(0, dtype=np.float32)
        w_active = np.zeros(0, dtype=bool)
        w_pos = np.zeros(0, dtype=np.float32)
        w_vel = np.zeros(0, dtype=np.float32)
        w_cool = np.zeros(0, dtype=np.float32)

    # 7 Floating 3D Sky Lanterns (Act I)
    vol_xyz = ref_xyz if len(canopy_idxs) > 0 else yard_xyz
    vx_lo, vx_hi = float(np.percentile(vol_xyz[:, 0], 10)), float(np.percentile(vol_xyz[:, 0], 90))
    vz_lo, vz_hi = float(np.percentile(vol_xyz[:, 2], 10)), float(np.percentile(vol_xyz[:, 2], 90))
    y_l_lo = float(np.percentile(yard_xyz[:, 1], 4)) - 0.10
    y_l_hi = float(np.percentile(yard_xyz[:, 1], 96)) + 0.14
    num_lan = 7
    lan_x0 = rng.uniform(vx_lo, vx_hi, size=num_lan).astype(np.float32)
    lan_z0 = rng.uniform(vz_lo, vz_hi, size=num_lan).astype(np.float32)
    lan_y = np.linspace(y_l_lo, y_l_hi, num_lan, dtype=np.float32)
    lan_vy = rng.uniform(0.08, 0.14, size=num_lan).astype(np.float32)
    lan_r = rng.uniform(0.08, 0.16, size=num_lan).astype(np.float32)
    lan_om = rng.uniform(0.45, 0.95, size=num_lan).astype(np.float32) * rng.choice([-1.0, 1.0], size=num_lan)
    lan_ph = rng.uniform(0.0, 2.0 * np.pi, size=num_lan).astype(np.float32)

    # Sparse diamond starlight oscillators
    star_freq = rng.uniform(0.90, 2.25, size=n).astype(np.float32)
    star_phase = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
    star_gate = (rng.random(n) < 0.30).astype(np.float32)

    return {
        "n": n,
        "scene_name": scene_name,
        "ctrl_count": len(controller_ids),
        "rng": rng,
        "num_drops": num_drops,
        "valid_idxs": valid_idxs,
        "valid_drops": valid_drops,
        "valid_s": valid_s,
        "drop_az": drop_az,
        "p_active": p_active,
        "p_pos": p_pos,
        "p_vel": p_vel,
        "p_tail": p_tail,
        "p_cool": p_cool,
        "p_hue": p_hue,
        "w_active": w_active,
        "w_pos": w_pos,
        "w_vel": w_vel,
        "w_cool": w_cool,
        "ring_idxs": ring_idxs,
        "ring_theta": ring_theta,
        "river_idxs": river_idxs,
        "river_u": river_u,
        "hedge_idxs": hedge_idxs,
        "hedge_u": hedge_u,
        "hedge_y01": hedge_y01,
        "hedge_z01": hedge_z01,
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
        "x_norm": x_norm,
        "z_norm": z_norm,
        "world_y01": world_y01,
        "wing_abs_x": wing_abs_x,
        "r_can": r_can,
        "theta_can": theta_can,
        "dist_pool": dist_pool,
        "journey_u": journey_u,
        "lan_x0": lan_x0,
        "lan_z0": lan_z0,
        "lan_y": lan_y,
        "lan_y_lo": y_l_lo,
        "lan_y_hi": y_l_hi,
        "lan_vy": lan_vy,
        "lan_r": lan_r,
        "lan_om": lan_om,
        "lan_ph": lan_ph,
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
        return np.zeros((0, 3), dtype=np.float32 if params.get("_float32") else np.uint8)

    st = ctx.state
    scene_name = str(getattr(ctx, "scene_name", "") or "")
    ctrl_count = len(getattr(ctx, "controller_ids", []) or [])
    if (
        st.get("n") != n
        or st.get("scene_name") != scene_name
        or st.get("ctrl_count") != ctrl_count
        or "dist_pool" not in st
    ):
        st.clear()
        st.update(_build_scene_topology(xyz, ctx))

    try:
        speed_mult = float(params.get("speed", 1.0))
    except (TypeError, ValueError):
        speed_mult = 1.0
    t_eff = float(t) * speed_mult
    dt = float(np.clip(getattr(ctx, "dt", 0.033), 0.0, 0.20))

    intensity = float(np.clip(params.get("intensity", 0.90), 0.10, 1.0))
    contrast = float(np.clip(params.get("contrast", 0.80), 0.0, 1.0))
    cascades_amt = float(np.clip(params.get("cascades", 0.82), 0.0, 1.0))
    sparkle_amt = float(np.clip(params.get("sparkle", 0.58), 0.0, 1.0))
    act_offset = float(params.get("act_offset", 0.0))

    # 110-second 5-Act continuous symphony clock
    act_cycle = 110.0
    sym_u = float((t_eff / act_cycle + act_offset) % 1.0)
    w0, w1, w2, w3, w4 = _act_weights(sym_u)

    # Deep velvet obsidian floor preserves holographic 3D contrast
    floor_scale = max(0.12, 1.20 - contrast)
    rgb = np.broadcast_to(_C_OBSIDIAN * floor_scale, (n, 3)).copy()

    x_n = st["x_norm"]
    z_n = st["z_norm"]
    y01 = st["world_y01"]
    dist_pool = st["dist_pool"]
    journey_u = st["journey_u"]

    ring_idxs = st["ring_idxs"]
    river_idxs = st["river_idxs"]
    hedge_idxs = st["hedge_idxs"]
    art_idxs = st["art_idxs"]
    tree_idxs = st["tree_idxs"]
    stair_idxs = st["stair_idxs"]
    yard_idxs = st["yard_idxs"]

    # ── ACT I (0.0-0.2): Kyoto Lantern Garden ────────────────────────────────────────────────────
    if w0 > 0.004:
        act_rgb = np.zeros((n, 3), dtype=np.float32)
        if len(yard_idxs) > 0:
            lan_y = st["lan_y"]
            y_lo_l, y_hi_l = st["lan_y_lo"], st["lan_y_hi"]
            y_span_l = max(0.25, y_hi_l - y_lo_l)
            if dt > 0.0:
                lan_y += dt * st["lan_vy"]
                wrap = lan_y > y_hi_l
                if np.any(wrap):
                    lan_y[wrap] = y_lo_l
            l_ph = st["lan_ph"] + t_eff * st["lan_om"]
            lx = st["lan_x0"] + st["lan_r"] * np.cos(l_ph)
            lz = st["lan_z0"] + st["lan_r"] * np.sin(l_ph)
            l_pos = np.stack([lx, lan_y, lz], axis=1)
            l_u = np.clip((lan_y - y_lo_l) / y_span_l, 0.0, 1.0)
            l_env = (np.maximum(0.0, np.sin(np.pi * l_u)) ** 0.6) * (0.86 + 0.14 * np.sin(t_eff * 6.5 + st["lan_ph"]))

            diff = st["yard_xyz"][:, None, :] - l_pos[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            core = np.exp(-d2 / (0.11 * 0.11)) * l_env[None, :]
            body = np.exp(-d2 / (0.20 * 0.20)) * l_env[None, :]
            corona = np.exp(-d2 / (0.30 * 0.30)) * l_env[None, :]

            l_col = (
                np.sum(core, axis=1)[:, None] * _C_GOLD * 1.15
                + np.sum(body, axis=1)[:, None] * _C_TANGERINE * 0.72
                + np.sum(corona, axis=1)[:, None] * _C_SAKURA * 0.42
            )
            act_rgb[yard_idxs] += l_col

        # Soft golden water ripple radiating from Bell Tent moon-pool
        rip_r = ((t_eff * 0.16) % 1.0) * 1.10
        rip = np.exp(-(((dist_pool - rip_r) / 0.055) ** 2)) * np.sin(np.pi * np.clip(rip_r / 1.10, 0.0, 1.0))
        act_rgb += _C_GOLD * (rip[:, None] * 0.38)

        if len(ring_idxs) > 0:
            th = st["ring_theta"]
            koi1 = (0.5 + 0.5 * np.cos(th - t_eff * 1.15)) ** 4.0
            koi2 = (0.5 + 0.5 * np.cos(th - t_eff * 1.15 + np.pi)) ** 4.0
            act_rgb[ring_idxs] = _C_GOLD * (0.18 + 0.95 * koi1)[:, None] + _C_SAKURA * (0.12 + 0.85 * koi2)[:, None]

        if len(river_idxs) > 0:
            ru = st["river_u"]
            fl = (0.5 + 0.5 * np.sin(ru * 6.0 * np.pi - t_eff * 1.1)) ** 3.0
            act_rgb[river_idxs] = _C_TANGERINE * (0.12 + 0.72 * fl)[:, None] + _C_GOLD * (fl ** 2 * 0.65)[:, None]

        if len(hedge_idxs) > 0:
            hu = st["hedge_u"]
            bud = (0.5 + 0.5 * np.sin(hu * 24.0 * np.pi + t_eff * 0.6) * np.cos(st["hedge_z01"] * 9.0 * np.pi - t_eff * 0.4)) ** 3.8
            act_rgb[hedge_idxs] = _C_SAKURA * (bud * 0.95)[:, None] + _C_GOLD * ((bud ** 2.0) * 0.55)[:, None]

        if len(art_idxs) > 0:
            au = st["art_u"]
            g1 = (0.5 + 0.5 * np.sin(au * 4.5 * np.pi - t_eff * 1.2)) ** 2.4
            act_rgb[art_idxs] = _C_SAKURA * (0.20 + 0.70 * (1.0 - g1))[:, None] + _C_GOLD * (0.18 + 0.90 * g1)[:, None]

        if len(tree_idxs) > 0:
            ty = st["tree_y01"]
            tth = st["tree_theta"]
            g_spiral = (0.5 + 0.5 * np.cos(tth * 2.0 + ty * 10.0 - t_eff * 1.25)) ** 3.5
            s_spiral = (0.5 + 0.5 * np.cos(tth * 2.0 - ty * 8.0 + t_eff * 0.9)) ** 3.5
            crown = np.clip((ty - 0.85) / 0.15, 0.0, 1.0) ** 1.6
            act_rgb[tree_idxs] = _C_GOLD * (g_spiral * 0.95 + crown)[:, None] + _C_SAKURA * (s_spiral * 0.80)[:, None]

        if len(stair_idxs) > 0:
            su = st["stair_u"]
            st_w = (0.5 + 0.5 * np.sin(su * 4.5 * np.pi - t_eff * 1.3)) ** 2.6
            act_rgb[stair_idxs] = _C_TANGERINE * 0.16 + _C_GOLD * (st_w * 0.92)[:, None] + _C_SAKURA * ((1.0 - st_w) * 0.35)[:, None]

        rgb += act_rgb * w0

    # ── ACT II (0.2-0.4): Arctic Borealis Cathedral ──────────────────────────────────────────────
    if w1 > 0.004:
        d1 = (z_n * 0.85 + x_n * 0.52) - (0.52 * np.sin(x_n * 2.1 - t_eff * 0.44) + 0.32 * np.cos(t_eff * 0.26))
        d2 = (x_n * 0.80 - z_n * 0.60) - (0.48 * np.cos(z_n * 2.3 + t_eff * 0.36) - 0.28 * np.sin(t_eff * 0.31))
        rays1 = 0.42 + 0.58 * (0.5 + 0.5 * np.sin(x_n * 8.5 - t_eff * 2.3)) ** 1.8
        rays2 = 0.42 + 0.58 * (0.5 + 0.5 * np.cos(z_n * 8.0 + t_eff * 1.9)) ** 1.8
        sheet1 = np.exp(-((d1 / 0.23) ** 2)) * rays1
        sheet2 = np.exp(-((d2 / 0.23) ** 2)) * rays2
        curtain = np.clip(np.maximum(sheet1, sheet2 * 0.92), 0.0, 1.0)

        # Authentic vertical aurora stratification along world_y01 (no muddy middle!)
        yc = np.clip(y01, 0.0, 1.15)
        w_rose = np.exp(-(((yc - 0.08) / 0.18) ** 2))
        w_em = np.exp(-(((yc - 0.42) / 0.26) ** 2))
        w_cy = np.exp(-(((yc - 0.68) / 0.24) ** 2))
        w_vio = np.exp(-(((yc - 0.98) / 0.24) ** 2))
        w_sum = np.maximum(1e-4, w_rose + w_em + w_cy + w_vio)
        aur_col = (
            (w_rose[:, None] * _C_AURORA_ROSE)
            + (w_em[:, None] * _C_AURORA_EMERALD)
            + (w_cy[:, None] * _C_AURORA_CYAN)
            + (w_vio[:, None] * _C_AURORA_VIOLET)
        ) / w_sum[:, None]

        act_rgb = aur_col * (curtain[:, None] * 1.08)

        # Ensure architectural borders & indoor sculptures shimmer brightly in aurora silk
        if len(ring_idxs) > 0:
            th = st["ring_theta"]
            sh1 = (0.5 + 0.5 * np.cos(2.0 * th - t_eff * 0.9)) ** 2.4
            act_rgb[ring_idxs] = np.maximum(act_rgb[ring_idxs], _mix(_C_AURORA_EMERALD, _C_AURORA_CYAN, sh1) * (0.28 + 0.78 * sh1)[:, None])
        if len(river_idxs) > 0:
            ru = st["river_u"]
            fl = (0.5 + 0.5 * np.sin(ru * 7.0 * np.pi - t_eff * 1.25)) ** 2.4
            act_rgb[river_idxs] = np.maximum(act_rgb[river_idxs], _mix(_C_AURORA_EMERALD, _C_AURORA_VIOLET, ru) * (0.20 + 0.80 * fl)[:, None])
        if len(art_idxs) > 0:
            ay = st["art_y01"]
            gl = (0.5 + 0.5 * np.sin(st["art_u"] * 5.0 * np.pi - t_eff * 1.4)) ** 2.0
            ac = _mix(_C_AURORA_ROSE, _C_AURORA_EMERALD, np.clip(ay * 1.5, 0.0, 1.0))
            ac = _mix(ac, _C_AURORA_VIOLET, np.clip((ay - 0.55) * 2.2, 0.0, 1.0))
            act_rgb[art_idxs] = ac * (0.28 + 0.82 * gl)[:, None]
        if len(tree_idxs) > 0:
            ty = st["tree_y01"]
            tth = st["tree_theta"]
            rib = (0.5 + 0.5 * np.cos(tth * 2.0 + ty * 9.0 - t_eff * 1.5)) ** 2.6
            tc = _mix(_C_AURORA_EMERALD, _C_AURORA_CYAN, ty)
            tc = _mix(tc, _C_AURORA_VIOLET, np.clip((ty - 0.65) * 2.8, 0.0, 1.0))
            act_rgb[tree_idxs] = tc * (0.25 + 0.85 * rib)[:, None]
        if len(stair_idxs) > 0:
            su = st["stair_u"]
            sw = (0.5 + 0.5 * np.sin(su * 5.0 * np.pi - t_eff * 1.5)) ** 2.2
            sc = _mix(_C_AURORA_EMERALD, _C_AURORA_CYAN, su)
            sc = _mix(sc, _C_AURORA_VIOLET, np.clip((su - 0.60) * 2.5, 0.0, 1.0))
            act_rgb[stair_idxs] = sc * (0.28 + 0.80 * sw)[:, None]

        rgb += act_rgb * w1

    # ── ACT III (0.4-0.6): Celestial Orrery (Twin Fire-and-Ice Spiral Galaxy) ────────────────────
    if w2 > 0.004:
        phi = st["theta_can"] + y01 * 4.4 + st["r_can"] * 2.5 - t_eff * 1.40
        arm_ice = (0.5 + 0.5 * np.cos(phi)) ** 6.0
        arm_fire = (0.5 + 0.5 * np.cos(phi + np.pi)) ** 6.0
        ice_spine = (0.5 + 0.5 * np.cos(phi)) ** 16.0
        fire_spine = (0.5 + 0.5 * np.cos(phi + np.pi)) ** 16.0

        ice_col = _mix(_C_ICE_BLUE, _C_ICE_CYAN, np.clip(y01 * 0.7 + 0.3 * arm_ice, 0.0, 1.0))
        fire_col = _mix(_C_FIRE_MAGENTA, _C_FIRE_GOLD, np.clip(y01 * 0.7 + 0.3 * arm_fire, 0.0, 1.0))
        act_rgb = (
            ice_col * (arm_ice[:, None] * 0.98)
            + _C_PEARL * (ice_spine[:, None] * 0.55)
            + fire_col * (arm_fire[:, None] * 0.98)
            + _C_GOLD * (fire_spine[:, None] * 0.55)
        )

        # Synchronized 7.0 s Relay Comet racing from Moon-Pool -> River -> Art -> Tree -> Stairs
        relay_u = (t_eff % 7.0) / 7.0
        comet_pulse = np.exp(-(((journey_u - relay_u * 1.10) / 0.055) ** 2))
        act_rgb += _C_PEARL * (comet_pulse[:, None] * 0.90)

        if len(ring_idxs) > 0:
            th = st["ring_theta"]
            a1 = (0.5 + 0.5 * np.cos(th - t_eff * 1.8)) ** 5.0
            a2 = (0.5 + 0.5 * np.cos(th - t_eff * 1.8 + np.pi)) ** 5.0
            act_rgb[ring_idxs] = _C_ICE_CYAN * (0.14 + 0.95 * a1)[:, None] + _C_FIRE_GOLD * (0.14 + 0.95 * a2)[:, None]
        if len(river_idxs) > 0:
            ru = st["river_u"]
            c_ice = (0.5 + 0.5 * np.sin(ru * 6.0 * np.pi - t_eff * 2.0)) ** 4.0
            c_fire = (0.5 + 0.5 * np.sin(ru * 6.0 * np.pi - t_eff * 2.0 + np.pi)) ** 4.0
            act_rgb[river_idxs] = _C_ICE_CYAN * (c_ice * 0.95)[:, None] + _C_FIRE_GOLD * (c_fire * 0.95)[:, None]
        if len(art_idxs) > 0:
            au = st["art_u"]
            ai = (0.5 + 0.5 * np.sin(au * 4.0 * np.pi - t_eff * 1.9)) ** 4.0
            af = (0.5 + 0.5 * np.sin(au * 4.0 * np.pi - t_eff * 1.9 + np.pi)) ** 4.0
            act_rgb[art_idxs] = _C_ICE_CYAN * (0.15 + 0.90 * ai)[:, None] + _C_FIRE_MAGENTA * (0.15 + 0.90 * af)[:, None]
        if len(tree_idxs) > 0:
            ty = st["tree_y01"]
            tth = st["tree_theta"]
            tp = tth + ty * 9.0 - t_eff * 2.1
            ti = (0.5 + 0.5 * np.cos(tp)) ** 4.5
            tf = (0.5 + 0.5 * np.cos(tp + np.pi)) ** 4.5
            crown = np.clip((ty - 0.85) / 0.15, 0.0, 1.0) ** 1.5
            act_rgb[tree_idxs] = _C_ICE_CYAN * (ti * 0.98)[:, None] + _C_FIRE_GOLD * (tf * 0.98)[:, None] + _C_PEARL * (crown * 0.85)[:, None]
        if len(stair_idxs) > 0:
            su = st["stair_u"]
            si = (0.5 + 0.5 * np.sin(su * 5.0 * np.pi - t_eff * 2.1)) ** 4.0
            sf = (0.5 + 0.5 * np.sin(su * 5.0 * np.pi - t_eff * 2.1 + np.pi)) ** 4.0
            act_rgb[stair_idxs] = _C_ICE_CYAN * (si * 0.95)[:, None] + _C_FIRE_GOLD * (sf * 0.95)[:, None]

        rgb += act_rgb * w2

    # ── ACT IV (0.6-0.8): The Tree of Souls (3D Spherical Lotus Domes) ───────────────────────────
    if w3 > 0.004:
        breath_period = 6.5
        b_u = (t_eff % breath_period) / breath_period
        dome_idx = int(t_eff // breath_period)
        dome_hue = float((dome_idx * 0.29 + 0.54) % 1.0)
        dome_col = _hsv_rgb(dome_hue, 0.96, 1.0)

        act_rgb = np.zeros((n, 3), dtype=np.float32)

        # Inhale gather at Bell Tent moon-pool (b_u < 0.24)
        if b_u < 0.26:
            in_env = float(np.sin(np.pi * np.clip(b_u / 0.26, 0.0, 1.0)))
            gather = np.exp(-((dist_pool / 0.19) ** 2)) * in_env
            act_rgb += _mix(dome_col, _C_PEARL, 0.45) * (gather[:, None] * 1.15)

        # Exhale 3D spherical Lotus Dome sweeping Moon-Pool -> Stairway Summit (b_u >= 0.20)
        if b_u >= 0.20:
            ex_u = (b_u - 0.20) / 0.80
            r_dome = ex_u * 1.18
            d_dome = dist_pool - r_dome
            shell = np.exp(-((d_dome / 0.056) ** 2))
            wake = np.where((d_dome <= 0.0) & (d_dome > -0.24), np.exp(d_dome * 11.0), 0.0) * 0.42
            ex_fade = float(np.sin(np.pi * np.clip(ex_u / 0.98, 0.0, 1.0))) ** 0.40
            env = (shell + wake) * ex_fade
            act_rgb += dome_col * (env[:, None] * 1.08) + _C_PEARL * ((shell * ex_fade) ** 2.2)[:, None] * 0.55

            # Stairway Summit Starburst when Lotus Dome strikes apex
            if len(stair_idxs) > 0 and ex_u > 0.65:
                burst = float(np.sin(np.pi * np.clip((ex_u - 0.65) / 0.35, 0.0, 1.0)))
                su = st["stair_u"]
                act_rgb[stair_idxs] += _C_GOLD * ((su ** 1.4) * burst * 1.05)[:, None] + _C_PEARL * ((su ** 3.0) * burst * 0.70)[:, None]

        # Moon-pool heart beacon
        if len(ring_idxs) > 0:
            th = st["ring_theta"]
            petal = (0.5 + 0.5 * np.cos(6.0 * th - t_eff * 1.2)) ** 2.6
            act_rgb[ring_idxs] = np.maximum(act_rgb[ring_idxs], dome_col * (0.35 + 0.75 * petal)[:, None])

        # Indoor Evergreen Tree responds to the Lotus Dome with rising emerald/gold sap pulse
        if len(tree_idxs) > 0:
            ty = st["tree_y01"]
            pulse_t = (0.5 + 0.5 * np.sin(ty * 6.0 - t_eff * 2.4)) ** 3.0
            act_rgb[tree_idxs] = np.maximum(act_rgb[tree_idxs], dome_col * (0.18 + 0.68 * pulse_t)[:, None])

        rgb += act_rgb * w3

    # ── ACT V (0.8-1.0): Aetheria Finale (Iridescent 3D Opal + Phoenix Wing Arch) ────────────────
    if w4 > 0.004:
        local_u = max(0.0, min(1.0, (sym_u - 0.80) / 0.20))
        # Smooth symphonic exhale over final 16% of Act V
        exhale = 1.0 if local_u < 0.82 else max(0.08, float(np.cos(0.5 * np.pi * (local_u - 0.82) / 0.18)))

        hue_opal = (journey_u * 0.78 + y01 * 0.30 - t_eff * 0.13) % 1.0
        wave_opal = (0.5 + 0.5 * np.sin(journey_u * 9.0 + y01 * 4.0 - t_eff * 1.35)) ** 2.2
        opal_rgb = _hsv_rgb(hue_opal, 0.93, (0.08 + 0.90 * wave_opal) * exhale)
        act_rgb = opal_rgb

        # Twin Symmetrical Phoenix Wing Arches sweeping outward across the cathedral
        if 0.08 <= local_u <= 0.82:
            wu = (local_u - 0.08) / 0.74
            w_env = float(np.sin(np.pi * wu)) ** 1.15
            span_pos = (wu * 2.0 % 1.0) * 1.60
            wax = st["wing_abs_x"]
            y_arch = 0.14 + 0.65 * np.sin(np.pi * np.clip(wax / 1.35, 0.0, 1.0))
            wing_band = np.exp(-(((wax - span_pos) / 0.22) ** 2))
            arch_band = np.exp(-(((y01 - y_arch) / 0.30) ** 2))
            ribs = 0.68 + 0.32 * np.cos(wax * 20.0 - wu * 14.0)
            wing_glow = wing_band * (0.35 + 0.65 * arch_band) * ribs * w_env
            act_rgb += _C_GOLD * (wing_glow[:, None] * 1.10) + _C_PEARL * ((wing_glow ** 2.0)[:, None] * 0.65)

        if len(ring_idxs) > 0:
            th = st["ring_theta"]
            ring_h = (th / (2.0 * np.pi) - t_eff * 0.18) % 1.0
            act_rgb[ring_idxs] = np.maximum(act_rgb[ring_idxs], _hsv_rgb(ring_h, 0.95, 0.95 * exhale))
        if len(stair_idxs) > 0:
            su = st["stair_u"]
            crest = np.clip((su - 0.68) / 0.32, 0.0, 1.0) ** 1.5
            act_rgb[stair_idxs] += _C_GOLD * (crest * exhale * 0.65)[:, None]

        rgb += act_rgb * w4

    # ── Harmonized Willow Cascades (Bottom U-Turn Masked) & Firefly Wisps ────────────────────────
    num_drops = st["num_drops"]
    if num_drops > 0 and cascades_amt > 0.01:
        rng: np.random.Generator = st["rng"]
        p_active: np.ndarray = st["p_active"]
        p_pos: np.ndarray = st["p_pos"]
        p_vel: np.ndarray = st["p_vel"]
        p_tail: np.ndarray = st["p_tail"]
        p_cool: np.ndarray = st["p_cool"]
        p_hue: np.ndarray = st["p_hue"]
        w_active: np.ndarray = st["w_active"]
        w_pos: np.ndarray = st["w_pos"]
        w_vel: np.ndarray = st["w_vel"]
        w_cool: np.ndarray = st["w_cool"]

        wind = 0.65 + 0.75 * (0.5 + 0.5 * np.cos(st["drop_az"] - t_eff * 0.38))

        if np.any(p_active) and dt > 0.0:
            glide = np.clip(1.12 - 0.45 * p_pos[p_active], 0.45, 1.15)
            p_pos[p_active] += dt * p_vel[p_active] * glide
            p_done = p_active & (p_pos > 1.04 + p_tail)
            if np.any(p_done):
                p_active[p_done] = False
                mean_wait = max(0.18, (1.14 - cascades_amt) * (2.2 if w3 > 0.4 else 3.4))
                p_cool[p_done] = rng.exponential(scale=mean_wait, size=int(np.sum(p_done))).astype(np.float32)

        p_wait = ~p_active
        if np.any(p_wait):
            p_cool[p_wait] -= dt * wind[p_wait]
            p_spawn = p_wait & (p_cool <= 0.0)
            if np.any(p_spawn):
                n_sp = int(np.sum(p_spawn))
                p_active[p_spawn] = True
                p_pos[p_spawn] = -0.04
                p_vel[p_spawn] = rng.uniform(0.26, 0.45, size=n_sp).astype(np.float32)
                p_tail[p_spawn] = rng.uniform(0.24, 0.42, size=n_sp).astype(np.float32)
                p_hue[p_spawn] = rng.random(n_sp).astype(np.float32)

        if np.any(w_active) and dt > 0.0:
            w_pos[w_active] -= dt * w_vel[w_active]
            w_done = w_active & (w_pos < -0.08)
            if np.any(w_done):
                w_active[w_done] = False
                w_cool[w_done] = rng.exponential(scale=max(1.0, 4.8 - 2.8 * cascades_amt), size=int(np.sum(w_done))).astype(np.float32)

        w_wait = ~w_active
        if np.any(w_wait):
            w_cool[w_wait] -= dt
            w_spawn = w_wait & (w_cool <= 0.0)
            if np.any(w_spawn):
                n_ws = int(np.sum(w_spawn))
                w_active[w_spawn] = True
                w_pos[w_spawn] = 0.90
                w_vel[w_spawn] = rng.uniform(0.15, 0.27, size=n_ws).astype(np.float32)

        v_idxs = st["valid_idxs"]
        v_drops = st["valid_drops"]
        v_s = st["valid_s"]
        skirt_fade = np.clip((0.95 - v_s) / 0.11, 0.0, 1.0)

        d_on = p_active[v_drops]
        if np.any(d_on):
            d_head = p_pos[v_drops]
            d_tail = p_tail[v_drops]
            behind = d_head - v_s
            tip = np.exp(-((behind / 0.036) ** 2))
            in_wake = (behind >= 0.0) & (behind <= d_tail * 1.7)
            wake_u = np.clip(behind / np.maximum(0.08, d_tail), 0.0, 2.0)
            wake = np.where(in_wake, np.exp(-wake_u * 2.5), 0.0)
            p_int = np.where(d_on, np.maximum(tip * 1.12, wake * 0.84) * skirt_fade, 0.0)
            # Boost cascades dramatically during Act IV Jewel Starfall
            p_int *= (0.35 + 0.72 * cascades_amt) * (0.68 + 0.55 * w3)

            # Act-harmonized pure hues (zero muddy cross-averaging)
            h_drop = p_hue[v_drops]
            if w3 >= max(w0, w1, w2, w4):
                drop_col = _hsv_rgb(h_drop, 0.96, 1.0)
            elif w0 >= max(w1, w2, w3, w4):
                drop_col = np.where(h_drop[:, None] < 0.65, _C_SAKURA, _C_GOLD)
            elif w1 >= max(w0, w2, w3, w4):
                drop_col = np.where(h_drop[:, None] < 0.55, _C_AURORA_EMERALD, _C_AURORA_CYAN)
            elif w2 >= max(w0, w1, w3, w4):
                drop_col = np.where(h_drop[:, None] < 0.5, _C_ICE_CYAN, _C_FIRE_GOLD)
            else:
                drop_col = _hsv_rgb((h_drop + t_eff * 0.05) % 1.0, 0.94, 1.0)

            drop_col = _mix(drop_col, _C_PEARL, np.clip(tip * 0.90, 0.0, 1.0))
            rgb[v_idxs] += drop_col * p_int[:, None]

        # Rising warm firefly wisps (brightest in Act I & Act V)
        firefly_gain = (0.35 + 0.65 * (w0 + w4)) * cascades_amt
        w_on = w_active[v_drops]
        if np.any(w_on) and firefly_gain > 0.02:
            w_dist = v_s - w_pos[v_drops]
            w_glow = np.exp(-((w_dist / 0.050) ** 2)) * np.where(w_on, 1.0, 0.0) * skirt_fade
            rgb[v_idxs] += _mix(_C_GOLD, _C_PEARL, np.clip(w_glow * 0.5, 0.0, 1.0)) * (w_glow[:, None] * firefly_gain)

    # ── Sparse Diamond Starlight Shimmer ─────────────────────────────────────────────────────────
    if sparkle_amt > 0.01:
        tw1 = 0.5 + 0.5 * np.sin(t_eff * st["star_freq"] + st["star_phase"])
        tw2 = 0.5 + 0.5 * np.cos(t_eff * (st["star_freq"] * 0.61) - st["star_phase"] * 1.5)
        spark = (tw1 ** 16.0) * (tw2 ** 6.0) * st["star_gate"] * (0.55 + 0.95 * sparkle_amt)
        rgb += _C_PEARL * spark[:, None]

    # ── Perceptual WS2812B Chroma-Preserving Tone Map & Gamma ────────────────────────────────────
    rgb = np.maximum(rgb, 0.0) * np.float32(0.30 + 0.85 * intensity)
    peak = np.max(rgb, axis=1, keepdims=True)
    mapped_peak = peak / (1.0 + 0.24 * peak)
    scale = np.where(peak > 1e-5, mapped_peak / np.maximum(peak, 1e-5), 1.0)
    rgb = rgb * scale

    rgb = np.power(np.clip(rgb, 0.0, 1.0), 1.32) * np.float32(255.0)
    return _finalize_rgb(rgb, params)
