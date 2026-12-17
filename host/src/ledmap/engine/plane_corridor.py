"""Universal Parallel-Planes 3D Corridor Effect (Zero-Code Reusable Venue Presets).

Defines two strictly parallel 3D planes:
  - Plane A (Start / Ceiling): dot(p, normal) == d_start   -> u = 0.0
  - Plane B (End / Floor):     dot(p, normal) == d_end     -> u = 1.0

LEDs outside [0, 1] are clipped dark (when clip_outside=True), automatically slicing off
bottom U-loops or canopy tips and segmenting each wire crossing between Plane A and Plane B
into discrete independent strand lanes. Supports 6 reusable animations + a live physical
`preview_planes` calibration view (Plane A = Cyan, Plane B = Coral, inside = dim white, outside = OFF).
"""
from __future__ import annotations

from typing import Any

import numpy as np

PLANE_ANIMATIONS = (
    "icy_shooting_stars",
    "matrix_rain",
    "fire_embers",
    "prism_comets",
    "laser_pulse",
    "aurora_curtain",
)

PLANE_CORRIDOR_DEFAULTS: dict[str, Any] = {
    "normal": [0.0, -1.0, 0.0],
    "d_start": -0.35,
    "d_end": 0.25,
    "clip_outside": True,
    "feather": 0.06,
    "controller_ids": [],
    "animation": "icy_shooting_stars",
    "preview_planes": False,
    "speed": 1.0,
    "density": 0.65,
    "tail": 0.36,
    "sparkle": 0.35,
    "ambient": 0.0,
}


def _unit_normal(raw: Any) -> np.ndarray:
    try:
        arr = np.asarray(raw, dtype=np.float32).reshape(3)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-6 and np.all(np.isfinite(arr)):
            return arr / norm
    except Exception:
        pass
    return np.array([0.0, -1.0, 0.0], dtype=np.float32)


def _smooth_1d(vals: np.ndarray, win: int = 5) -> np.ndarray:
    n = len(vals)
    if n < 3:
        return vals.copy()
    w = min(win, n if n % 2 == 1 else n - 1)
    if w < 3:
        return vals.copy()
    pad = w // 2
    padded = np.pad(vals, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(w, dtype=np.float32) / float(w), mode="valid")


def _hsv_to_rgb_f(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    h = np.mod(h, 1.0)
    i = np.floor(h * 6.0).astype(np.int32)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    im = i % 6
    r = np.select([im == 0, im == 1, im == 2, im == 3, im == 4, im == 5], [v, q, p, p, t, v])
    g = np.select([im == 0, im == 1, im == 2, im == 3, im == 4, im == 5], [t, v, v, q, p, p])
    b = np.select([im == 0, im == 1, im == 2, im == 3, im == 4, im == 5], [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=1)


def _split_monotone_runs(u_vals: np.ndarray, min_reversal: float = 0.16) -> list[tuple[int, int]]:
    """Split an inside-corridor run at major U-turn reversals so every lane flows Plane A -> Plane B."""
    m = len(u_vals)
    if m < 4:
        return [(0, m - 1)] if m > 0 else []
    us = _smooth_1d(u_vals, win=5)
    cuts = [0]
    direction = 0  # +1 increasing u, -1 decreasing u
    ext_i = 0
    ext_v = float(us[0])

    for i in range(1, m):
        v = float(us[i])
        if direction == 0:
            if v - ext_v >= min_reversal:
                direction = 1
                ext_i, ext_v = i, v
            elif ext_v - v >= min_reversal:
                direction = -1
                ext_i, ext_v = i, v
        elif direction == 1:
            if v > ext_v:
                ext_i, ext_v = i, v
            elif ext_v - v >= min_reversal:
                if ext_i - cuts[-1] >= 3:
                    cuts.append(ext_i)
                direction = -1
                ext_i, ext_v = i, v
        else:
            if v < ext_v:
                ext_i, ext_v = i, v
            elif v - ext_v >= min_reversal:
                if ext_i - cuts[-1] >= 3:
                    cuts.append(ext_i)
                direction = 1
                ext_i, ext_v = i, v

    cuts.append(m - 1)
    runs: list[tuple[int, int]] = []
    for k in range(len(cuts) - 1):
        a, b = cuts[k], cuts[k + 1]
        if b - a >= 2:
            runs.append((a, b))
    return runs or [(0, m - 1)]


def build_corridor_lanes(
    xyz: np.ndarray,
    ctx: Any,
    normal: np.ndarray,
    d_start: float,
    d_end: float,
    controller_ids: list[str],
) -> dict[str, Any]:
    """Project LEDs between Plane A (u=0) and Plane B (u=1) and segment discrete wire lanes."""
    n = len(xyz)
    span = max(1e-4, float(d_end - d_start))
    proj = xyz @ normal
    u = ((proj - float(d_start)) / span).astype(np.float32)

    ctrl_filter = set(str(c) for c in controller_ids if c)
    if ctrl_filter and ctx is not None and ctx.masks_by_id:
        allowed = np.zeros(n, dtype=bool)
        for cid in ctrl_filter:
            m = ctx.masks_by_id.get(cid)
            if m is not None:
                allowed |= m
    else:
        allowed = np.ones(n, dtype=bool)

    inside = allowed & (u >= 0.0) & (u <= 1.0)
    lane_id = np.full(n, -1, dtype=np.int32)
    num_lanes = 0

    if ctx is not None and ctx.masks_by_id:
        for cid, c_mask in ctx.masks_by_id.items():
            if ctrl_filter and cid not in ctrl_filter:
                continue
            idxs = np.flatnonzero(c_mask)
            if len(idxs) == 0:
                continue
            buses = ctx.bus_lengths.get(cid) or [int(ctx.led_indices[idxs].max()) + 1]
            bus_off = 0
            for blen in buses:
                b_end = bus_off + int(blen)
                local = idxs[(ctx.led_indices[idxs] >= bus_off) & (ctx.led_indices[idxs] < b_end)]
                bus_off = b_end
                if len(local) < 3:
                    continue
                order = np.argsort(ctx.led_indices[local])
                local = local[order]
                l_idx = ctx.led_indices[local]
                l_in = inside[local]
                l_u = u[local]

                # Split contiguous in-corridor segments along the physical wire
                seg_start = -1
                segments: list[tuple[int, int]] = []
                for pos in range(len(local)):
                    if l_in[pos]:
                        if seg_start < 0:
                            seg_start = pos
                        elif l_idx[pos] - l_idx[pos - 1] > 14:
                            if pos - seg_start >= 3:
                                segments.append((seg_start, pos - 1))
                            seg_start = pos
                    else:
                        if seg_start >= 0:
                            if pos - seg_start >= 3:
                                segments.append((seg_start, pos - 1))
                            seg_start = -1
                if seg_start >= 0 and len(local) - seg_start >= 3:
                    segments.append((seg_start, len(local) - 1))

                for a, b in segments:
                    sub_u = l_u[a : b + 1]
                    for ra, rb in _split_monotone_runs(sub_u):
                        run_idxs = local[a + ra : a + rb + 1]
                        if len(run_idxs) >= 3:
                            lane_id[run_idxs] = num_lanes
                            num_lanes += 1
    else:
        # Fallback when invoked without controller metadata: single lane for all inside LEDs
        if np.any(inside):
            lane_id[inside] = 0
            num_lanes = 1

    # Also assign any stray isolated inside LEDs to nearest neighbor lane or lane 0 so nothing flickers
    rng = np.random.default_rng(20261129)
    active = np.zeros(num_lanes, dtype=bool)
    head = np.zeros(num_lanes, dtype=np.float32)
    cooldown = rng.uniform(0.0, 2.8, size=num_lanes).astype(np.float32)
    star_speed = rng.uniform(0.65, 1.38, size=num_lanes).astype(np.float32)
    star_tail = rng.uniform(0.75, 1.32, size=num_lanes).astype(np.float32)
    lane_hue = rng.uniform(0.0, 1.0, size=num_lanes).astype(np.float32)
    if num_lanes > 0:
        init_on = rng.random(num_lanes) < 0.28
        if not np.any(init_on):
            init_on[0] = True
        active[init_on] = True
        head[init_on] = rng.uniform(0.0, 0.72, size=int(np.sum(init_on))).astype(np.float32)
        cooldown[init_on] = 0.0

    valid = lane_id >= 0
    return {
        "n": n,
        "u": u,
        "allowed": allowed,
        "inside": inside,
        "lane_id": lane_id,
        "num_lanes": num_lanes,
        "valid_idxs": np.flatnonzero(valid),
        "valid_lanes": lane_id[valid],
        "valid_u": u[valid],
        "rng": rng,
        "active": active,
        "head": head,
        "cooldown": cooldown,
        "star_speed": star_speed,
        "star_tail": star_tail,
        "lane_hue": lane_hue,
        "sparkle_phase": rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32),
        "sparkle_freq": rng.uniform(7.0, 15.0, size=n).astype(np.float32),
    }


def _render_preview_planes(u: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Physical light preview: Plane A = Cyan, Plane B = Amber/Coral, inside = soft dim white, outside = OFF."""
    n = len(u)
    out = np.zeros((n, 3), dtype=np.float32)
    inside = allowed & (u >= 0.0) & (u <= 1.0)
    # Soft dim cool white across the active corridor so bounds stand out clearly
    out[inside] = (0.12, 0.16, 0.22)

    # Crisp glowing bands right on Plane A (u ~ 0) and Plane B (u ~ 1)
    band_a = np.where(allowed, np.exp(-((u / 0.065) ** 2)), 0.0)
    band_b = np.where(allowed, np.exp(-(((u - 1.0) / 0.065) ** 2)), 0.0)

    # Plane A (Start / Ceiling) -> bright Ice Cyan (0, 0.90, 1.0)
    out[:, 0] = np.clip(out[:, 0] * (1.0 - band_a) + band_a * 0.0, 0.0, 1.0)
    out[:, 1] = np.clip(out[:, 1] * (1.0 - band_a) + band_a * 0.90, 0.0, 1.0)
    out[:, 2] = np.clip(out[:, 2] * (1.0 - band_a) + band_a * 1.00, 0.0, 1.0)

    # Plane B (End / Floor) -> bright Coral/Amber (1.0, 0.38, 0.06)
    out[:, 0] = np.clip(out[:, 0] * (1.0 - band_b) + band_b * 1.00, 0.0, 1.0)
    out[:, 1] = np.clip(out[:, 1] * (1.0 - band_b) + band_b * 0.38, 0.0, 1.0)
    out[:, 2] = np.clip(out[:, 2] * (1.0 - band_b) + band_b * 0.06, 0.0, 1.0)

    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


def effect_plane_corridor(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Universal 3D corridor shader animating LEDs between two draggable parallel planes."""
    n = len(xyz)
    if n == 0:
        return np.zeros((0, 3), dtype=np.uint8)

    normal = _unit_normal(params.get("normal", [0.0, -1.0, 0.0]))
    d_start = float(params.get("d_start", -0.35))
    d_end = float(params.get("d_end", 0.25))
    if d_end <= d_start + 0.02:
        d_end = d_start + 0.02
    clip_outside = bool(params.get("clip_outside", True))
    feather = float(np.clip(params.get("feather", 0.06), 0.0, 0.30))
    controller_ids = list(params.get("controller_ids") or [])
    animation = str(params.get("animation", "icy_shooting_stars"))
    preview_planes = bool(params.get("preview_planes", False))

    sig = (
        n,
        round(float(normal[0]), 4),
        round(float(normal[1]), 4),
        round(float(normal[2]), 4),
        round(d_start, 4),
        round(d_end, 4),
        tuple(sorted(str(c) for c in controller_ids)),
    )

    state_store = ctx.state if ctx is not None else {}
    if state_store.get("_corridor_sig") != sig:
        state_store.clear()
        state_store.update(build_corridor_lanes(xyz, ctx, normal, d_start, d_end, controller_ids))
        state_store["_corridor_sig"] = sig

    u: np.ndarray = state_store["u"]
    allowed: np.ndarray = state_store["allowed"]

    if preview_planes:
        return _render_preview_planes(u, allowed)

    # Edge feather mask (softly fades right at Plane A and Plane B when clipping)
    if clip_outside:
        if feather > 1e-4:
            edge_a = np.clip(u / feather, 0.0, 1.0)
            edge_b = np.clip((1.0 - u) / feather, 0.0, 1.0)
            corridor_mask = np.where(allowed & (u >= 0.0) & (u <= 1.0), np.minimum(edge_a, edge_b), 0.0)
        else:
            corridor_mask = np.where(allowed & (u >= 0.0) & (u <= 1.0), 1.0, 0.0)
    else:
        corridor_mask = np.where(allowed, 1.0, 0.0)

    density = float(np.clip(params.get("density", 0.65), 0.05, 1.0))
    tail_len = float(np.clip(params.get("tail", 0.36), 0.08, 0.95))
    sparkle_amt = float(np.clip(params.get("sparkle", 0.35), 0.0, 1.0))
    ambient = float(np.clip(params.get("ambient", 0.0), 0.0, 1.0))
    dt = float(np.clip(getattr(ctx, "dt", 0.033), 0.0, 0.20))
    beat, swell, air = params.get("_music", (0., 0., 0.))
    echo = params.get("_music_tail", (0.,))[0]

    out = np.zeros((n, 3), dtype=np.float32)

    # ── Synchronized Planar Animations (laser_pulse, aurora_curtain) ──
    if animation == "laser_pulse":
        tail_len *= 1 + 0.18 * echo + 0.15 * swell
        cycle = (t * 0.65) % 1.0
        pos = -0.02 + cycle * (1.06 + tail_len)
        behind = pos - u + 0.08 * beat * np.sin(np.pi * cycle)
        head_glow = np.exp(-((behind / (0.035 + 0.01 * air)) ** 2))
        in_tail = (behind >= 0.0) & (behind <= tail_len * 1.6)
        tail_glow = np.where(in_tail, np.exp(-(behind / max(0.05, tail_len)) * 2.5), 0.0)
        inten = np.maximum(head_glow, tail_glow) * corridor_mask
        hue = (0.54 + 0.16 * u + t * 0.05) % 1.0
        sat = np.clip(1.0 - head_glow * 0.85, 0.0, 1.0)
        out = _hsv_to_rgb_f(hue, sat, inten)
        return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)

    if animation == "aurora_curtain":
        # Flowing northern lights bounded cleanly between Plane A and Plane B
        # Build two tangent axes orthogonal to normal
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(normal[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        t1 = np.cross(normal, ref)
        t1 /= max(1e-6, float(np.linalg.norm(t1)))
        t2 = np.cross(normal, t1)
        s1 = xyz @ t1
        s2 = xyz @ t2
        wave = (
            np.sin(s1 * 3.8 + t * 0.9 + u * 2.5 + 1.2 * swell) * 0.5
            + np.cos(s2 * 3.1 - t * 0.7 + u * (3.2 + 0.6 * (beat - echo)) - 0.8 * beat) * 0.5
        )
        curtain = np.clip(0.45 + 0.55 * wave, 0.0, 1.0)
        # Emerald -> cyan -> violet aurora band
        hue = (0.42 + 0.24 * (0.5 + 0.5 * np.sin(s1 * 1.8 - t * 0.35 + u * 1.6 + 0.55 * air))) % 1.0
        sat = np.full(n, 0.88, dtype=np.float32)
        val = (curtain ** 1.4) * corridor_mask
        out = _hsv_to_rgb_f(hue, sat, val)
        return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)

    # ── Per-Lane Discrete Shooting/Falling Animations ──
    if ambient > 0.005:
        amb = ambient * 0.24 * corridor_mask
        if animation == "matrix_rain":
            out[:, 1] = amb * 0.65
        elif animation == "fire_embers":
            out[:, 0] = amb * 0.85
            out[:, 1] = amb * 0.22
        else:
            out[:, 0] = amb * 0.10
            out[:, 1] = amb * 0.42
            out[:, 2] = amb * 0.95

    num_lanes = int(state_store["num_lanes"])
    if num_lanes == 0:
        return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)

    active: np.ndarray = state_store["active"]
    head: np.ndarray = state_store["head"]
    cooldown: np.ndarray = state_store["cooldown"]
    star_speed: np.ndarray = state_store["star_speed"]
    star_tail: np.ndarray = state_store["star_tail"]
    lane_hue: np.ndarray = state_store["lane_hue"]
    rng: np.random.Generator = state_store["rng"]

    if np.any(active):
        head[active] += dt * 0.95 * star_speed[active]
        finished = active & (head > 1.0 + tail_len * star_tail + 0.14)
        if np.any(finished):
            n_fin = int(np.sum(finished))
            active[finished] = False
            mean_wait = max(0.30, (1.15 - density) * 4.8)
            cooldown[finished] = rng.exponential(scale=mean_wait, size=n_fin).astype(np.float32)

    waiting = ~active
    if np.any(waiting):
        cooldown[waiting] -= dt
        spawn = waiting & (cooldown <= 0.0)
        if np.any(spawn):
            n_sp = int(np.sum(spawn))
            active[spawn] = True
            head[spawn] = -0.04
            star_speed[spawn] = rng.uniform(0.65, 1.38, size=n_sp).astype(np.float32)
            star_tail[spawn] = rng.uniform(0.75, 1.32, size=n_sp).astype(np.float32)
            lane_hue[spawn] = rng.uniform(0.0, 1.0, size=n_sp).astype(np.float32)

    v_idxs = state_store["valid_idxs"]
    v_lanes = state_store["valid_lanes"]
    v_u = state_store["valid_u"]
    v_mask = corridor_mask[v_idxs]

    d_active = active[v_lanes]
    if np.any(d_active):
        d_head = head[v_lanes]
        d_tail = np.maximum(0.06, tail_len * star_tail[v_lanes]) * (1 + 0.32 * beat + 0.23 * echo + 0.24 * air + 0.18 * swell)
        behind = d_head - v_u

        head_glow = np.exp(-((behind / 0.032) ** 2))
        in_tail = (behind >= 0.0) & (behind <= d_tail * 1.65)
        tail_u = np.clip(behind / d_tail, 0.0, 2.0)
        tail_glow = np.where(in_tail, np.exp(-tail_u * 2.55), 0.0)
        intensity = np.where(d_active, np.maximum(head_glow, tail_glow) * v_mask, 0.0)

        if sparkle_amt > 0.01:
            tw = 0.5 + 0.5 * np.sin(t * state_store["sparkle_freq"][v_idxs] + state_store["sparkle_phase"][v_idxs])
            spark = (tw ** 5.0) * sparkle_amt * tail_glow * v_mask * d_active
        else:
            spark = 0.0

        whiteness = np.clip(head_glow * 1.15 + np.exp(-np.maximum(behind, 0.0) / (d_tail * 0.16)) * 0.55, 0.0, 1.0)
        mid_mix = np.exp(-np.maximum(behind, 0.0) / (d_tail * 0.52))

        if animation == "matrix_rain":
            r_col = np.clip(intensity * (0.02 + 0.92 * whiteness) + spark * 0.55, 0.0, 1.0)
            g_col = np.clip(intensity * (0.85 + 0.15 * whiteness) + spark * 1.0, 0.0, 1.0)
            b_col = np.clip(intensity * (0.12 + 0.82 * whiteness) + spark * 0.50, 0.0, 1.0)
        elif animation == "fire_embers":
            r_col = np.clip(intensity * (0.95 + 0.05 * whiteness) + spark * 1.0, 0.0, 1.0)
            g_col = np.clip(intensity * (0.12 + 0.55 * mid_mix + 0.33 * whiteness) + spark * 0.72, 0.0, 1.0)
            b_col = np.clip(intensity * (0.01 + 0.72 * whiteness) + spark * 0.25, 0.0, 1.0)
        elif animation == "prism_comets":
            h = (lane_hue[v_lanes] + tail_u * 0.22) % 1.0
            s = np.clip(1.0 - whiteness * 0.88, 0.0, 1.0)
            rgb_p = _hsv_to_rgb_f(h, s, intensity)
            r_col = np.clip(rgb_p[:, 0] + spark * 0.9, 0.0, 1.0)
            g_col = np.clip(rgb_p[:, 1] + spark * 0.9, 0.0, 1.0)
            b_col = np.clip(rgb_p[:, 2] + spark * 0.9, 0.0, 1.0)
        else:  # icy_shooting_stars (default)
            r_col = np.clip(intensity * (0.04 + 0.96 * whiteness) + spark * 0.85, 0.0, 1.0)
            g_col = np.clip(intensity * (0.22 + 0.52 * mid_mix + 0.26 * whiteness) + spark * 0.95, 0.0, 1.0)
            b_col = np.clip(intensity * (0.88 + 0.12 * whiteness) + spark * 1.0, 0.0, 1.0)

        out[v_idxs, 0] = np.maximum(out[v_idxs, 0], r_col)
        out[v_idxs, 1] = np.maximum(out[v_idxs, 1], g_col)
        out[v_idxs, 2] = np.maximum(out[v_idxs, 2], b_col)

    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
