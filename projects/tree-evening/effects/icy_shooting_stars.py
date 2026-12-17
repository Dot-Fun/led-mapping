"""Icy Shooting Stars — bespoke per-scene mode for tree-evening.

Automatically splits every U-shaped draped tree strand (PERL4, AMMO6, AMMO4)
into individual vertical top->bottom hanging drops using 3D height y(led_index),
cuts off the bottom "U" bend of each strand to pure black, and launches random
bright-white -> icy-cyan -> glacier-blue shooting stars falling down the tree.
"""
from __future__ import annotations

from typing import Any

import numpy as np

NAME = "Icy Shooting Stars"
DESCRIPTION = "White-tipped icy blue meteors falling randomly down each tree strand (bottom U-turns masked dark)."
DEFAULTS = {
    "speed": 1.0,
    "density": 0.65,
    "tail": 0.36,
    "bottom_cut": 0.22,
    "sparkle": 0.35,
    "ambient_ice": 0.0,
}

# Tree controllers whose draped strands spawn falling stars
TREE_CONTROLLER_TOKENS = ("perl4", "ammo6", "ammo4")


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
    """Alternating sequence of (index, 'peak'|'trough') with at least min_swing vertical travel."""
    n = len(y)
    if n < 6:
        return []
    extrema: list[tuple[int, str]] = []
    # Track candidate peak & trough while walking along the wire
    cur_type: str | None = None
    hi_i = 0
    hi_v = float(y[0])
    lo_i = 0
    lo_v = float(y[0])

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
        else:  # seeking_peak
            if v > hi_v:
                hi_v, hi_i = v, i
            elif hi_v - v >= min_swing:
                extrema.append((hi_i, "peak"))
                cur_type = "seeking_trough"
                lo_i, lo_v = i, v

    # Append final trailing extremum if meaningful
    if cur_type == "seeking_trough" and (not extrema or lo_i > extrema[-1][0] + 3):
        extrema.append((lo_i, "trough"))
    elif cur_type == "seeking_peak" and (not extrema or hi_i > extrema[-1][0] + 3):
        extrema.append((hi_i, "peak"))

    # Include start / end endpoints as virtual bounds when separated cleanly from first/last extremum
    if extrema:
        first_i, first_kind = extrema[0]
        if first_i >= 5:
            extrema.insert(0, (0, "trough" if first_kind == "peak" else "peak"))
        last_i, last_kind = extrema[-1]
        if (n - 1) - last_i >= 5:
            extrema.append((n - 1, "trough" if last_kind == "peak" else "peak"))
    else:
        extrema = [(0, "peak" if y[0] >= y[-1] else "trough"), (n - 1, "trough" if y[0] >= y[-1] else "peak")]
    return extrema


def _build_tree_drops(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    """Segment every tree GPIO bus into individual vertical top->bottom drops."""
    n = len(xyz)
    drop_id = np.full(n, -1, dtype=np.int32)
    drop_s = np.zeros(n, dtype=np.float32)  # 0.0 at canopy top -> 1.0 at bottom U-trough
    tree_mask = np.zeros(n, dtype=bool)
    num_drops = 0

    for cid, c_mask in ctx.masks_by_id.items():
        idxs = np.flatnonzero(c_mask)
        if len(idxs) < 6:
            continue
        cname = ctx.controller_names[int(idxs[0])].lower()
        if not any(tok in cname for tok in TREE_CONTROLLER_TOKENS):
            continue
        tree_mask[idxs] = True

        # Split by GPIO bus boundaries so we never join unrelated pins
        buses = ctx.bus_lengths.get(cid) or [int(ctx.led_indices[idxs].max()) + 1]
        bus_off = 0
        for blen in buses:
            b_end = bus_off + int(blen)
            local = idxs[(ctx.led_indices[idxs] >= bus_off) & (ctx.led_indices[idxs] < b_end)]
            bus_off = b_end
            if len(local) < 6:
                continue
            order = np.argsort(ctx.led_indices[local])
            local = local[order]
            y_raw = xyz[local, 1].astype(np.float32)
            y_smooth = _smooth_1d(y_raw, win=7)

            span = float(np.percentile(y_smooth, 95) - np.percentile(y_smooth, 5))
            min_swing = max(0.08, 0.18 * span)
            extrema = _find_prominent_extrema(y_smooth, min_swing=min_swing)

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
                # True downward fall progress: 0.0 at top of drop -> 1.0 at bottom U-trough
                s = np.clip((y_hi - seg_y) / (y_hi - y_lo), 0.0, 1.0)
                drop_id[seg_idxs] = num_drops
                drop_s[seg_idxs] = s
                num_drops += 1

    valid = drop_id >= 0
    rng = np.random.default_rng(20261129)

    # Pre-initialize per-drop independent meteor state (staggered so stars fall immediately!)
    active = np.zeros(num_drops, dtype=bool)
    head = np.zeros(num_drops, dtype=np.float32)
    cooldown = rng.uniform(0.0, 3.2, size=num_drops).astype(np.float32)
    star_speed = rng.uniform(0.62, 1.35, size=num_drops).astype(np.float32)
    star_tail = rng.uniform(0.75, 1.30, size=num_drops).astype(np.float32)
    # Kick off ~20% of drops immediately so the tree comes alive on frame 1
    if num_drops > 0:
        init_on = rng.random(num_drops) < 0.22
        active[init_on] = True
        head[init_on] = rng.uniform(-0.1, 0.65, size=int(np.sum(init_on))).astype(np.float32)
        cooldown[init_on] = 0.0

    sparkle_phase = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
    sparkle_freq = rng.uniform(7.0, 15.0, size=n).astype(np.float32)

    return {
        "n": n,
        "num_drops": num_drops,
        "drop_id": drop_id,
        "drop_s": drop_s,
        "valid": valid,
        "valid_idxs": np.flatnonzero(valid),
        "valid_drops": drop_id[valid],
        "valid_s": drop_s[valid],
        "tree_mask": tree_mask,
        "rng": rng,
        "active": active,
        "head": head,
        "cooldown": cooldown,
        "star_speed": star_speed,
        "star_tail": star_tail,
        "sparkle_phase": sparkle_phase,
        "sparkle_freq": sparkle_freq,
    }


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any) -> np.ndarray:
    n = len(xyz)
    if n == 0:
        return np.zeros((0, 3), dtype=np.uint8)

    st = ctx.state
    if st.get("n") != n or "drop_id" not in st:
        st.clear()
        st.update(_build_tree_drops(xyz, ctx))

    num_drops = st["num_drops"]
    out = np.zeros((n, 3), dtype=np.float32)

    density = float(np.clip(params.get("density", 0.65), 0.05, 1.0))
    tail_len = float(np.clip(params.get("tail", 0.36), 0.08, 0.90))
    bottom_cut = float(np.clip(params.get("bottom_cut", 0.22), 0.0, 0.50))
    sparkle_amt = float(np.clip(params.get("sparkle", 0.35), 0.0, 1.0))
    ambient_ice = float(np.clip(params.get("ambient_ice", 0.0), 0.0, 1.0))

    # Optional subtle icy ambient glow (default 0.0 = pure dark night sky so stars pop!)
    if ambient_ice > 0.005:
        amb = ambient_ice * 0.25
        out[:, 0] = amb * 0.12
        out[:, 1] = amb * 0.45
        out[:, 2] = amb * 1.00

    if num_drops == 0:
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)

    dt = float(np.clip(ctx.dt, 0.0, 0.20))
    active: np.ndarray = st["active"]
    head: np.ndarray = st["head"]
    cooldown: np.ndarray = st["cooldown"]
    star_speed: np.ndarray = st["star_speed"]
    star_tail: np.ndarray = st["star_tail"]
    rng: np.random.Generator = st["rng"]

    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    # Temper the shared clock so the white tip still crosses short drops smoothly.
    dt /= 1.0 + 0.6 * beat
    visible_end = max(0.25, 1.0 - bottom_cut)

    # Advance active falling stars downward (head moves 0.0 -> visible_end + tail)
    if np.any(active):
        head[active] += dt * 0.95 * star_speed[active]
        finished = active & (head > visible_end + tail_len * star_tail + 0.12)
        if np.any(finished):
            n_fin = int(np.sum(finished))
            active[finished] = False
            # Higher density -> shorter random wait between stars per strand
            mean_wait = max(0.35, (1.15 - density) * 5.2)
            cooldown[finished] = rng.exponential(scale=mean_wait, size=n_fin).astype(np.float32)

    # Tick cooldowns & spawn new random shooting stars
    waiting = ~active
    if np.any(waiting):
        cooldown[waiting] -= dt
        spawn = waiting & (cooldown <= 0.0)
        if np.any(spawn):
            n_sp = int(np.sum(spawn))
            active[spawn] = True
            head[spawn] = -0.04
            star_speed[spawn] = rng.uniform(0.62, 1.38, size=n_sp).astype(np.float32)
            star_tail[spawn] = rng.uniform(0.75, 1.32, size=n_sp).astype(np.float32)

    # Vectorized rendering across all valid tree-drop LEDs (<0.4 ms for 2,500+ LEDs!)
    v_idxs = st["valid_idxs"]
    v_drops = st["valid_drops"]
    v_s = st["valid_s"]

    d_active = active[v_drops]
    if np.any(d_active):
        d_head = head[v_drops]
        d_tail = np.maximum(0.06, tail_len * star_tail[v_drops])

        # Retract the extra wake before the star retires at its original cutoff.
        remaining = np.clip((visible_end + d_tail - d_head) / d_tail, 0.0, 1.0)
        d_tail *= 1.0 + remaining * (0.55 * swell + 0.4 * treble + 0.3 * echo)

        # Distance behind the leading white tip: 0 at tip, positive along trailing wake
        behind = d_head - v_s

        # Smooth leading nose (glides across pixels without stepping) + exponential icy tail
        head_glow = np.exp(-((behind / (0.032 + 0.012 * beat + 0.015 * swell)) ** 2))
        in_tail = (behind >= 0.0) & (behind <= d_tail * 1.65)
        tail_u = np.clip(behind / d_tail, 0.0, 2.0)
        # Lengthen the luminous wake without changing the lifetime or spawning new stars.
        bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
        tail_glow = np.where(in_tail, np.exp(-tail_u * (2.55 - 0.25 * bass)), 0.0)

        # Hard bottom U-turn cut-off with a crisp soft fade right before the cut
        fade_band = 0.07
        u_mask = np.clip((visible_end - v_s) / fade_band, 0.0, 1.0)
        # Also keep everything below visible_end strictly 0
        u_mask = np.where(v_s <= visible_end, u_mask, 0.0)

        intensity = np.where(d_active, np.maximum(head_glow, tail_glow) * u_mask, 0.0)

        # Subtle icy crystal shimmer along the wake
        if sparkle_amt > 0.01:
            tw = 0.5 + 0.5 * np.sin(t * st["sparkle_freq"][v_idxs] + st["sparkle_phase"][v_idxs])
            spark = (tw ** 5.0) * sparkle_amt * tail_glow * u_mask * d_active
        else:
            spark = 0.0

        # Icy shooting star color ramp:
        #   tip (tail_u ~ 0): pure blazing white (1.0, 1.0, 1.0)
        #   mid wake (tail_u ~ 0.35): bright ice cyan (0.55, 0.92, 1.0)
        #   deep tail (tail_u ~ 1.0): rich winter glacier blue (0.04, 0.32, 0.95)
        whiteness = np.clip(head_glow * 1.15 + np.exp(-np.maximum(behind, 0.0) / (d_tail * 0.16)) * 0.55, 0.0, 1.0)
        cyan_mix = np.exp(-np.maximum(behind, 0.0) / (d_tail * (0.52 + 0.05 * mid)))

        r_col = np.clip(intensity * (0.04 + 0.96 * whiteness) + spark * 0.85, 0.0, 1.0)
        g_col = np.clip(intensity * (0.22 + 0.52 * cyan_mix + 0.26 * whiteness) + spark * 0.95, 0.0, 1.0)
        b_col = np.clip(intensity * (0.88 + 0.12 * whiteness) + spark * 1.0, 0.0, 1.0)

        out[v_idxs, 0] = np.maximum(out[v_idxs, 0], r_col)
        out[v_idxs, 1] = np.maximum(out[v_idxs, 1], g_col)
        out[v_idxs, 2] = np.maximum(out[v_idxs, 2], b_col)

    # Strictly zero out bottom U-bends on tree strands even if ambient_ice > 0
    if bottom_cut > 0.0:
        cut_mask = st["valid"] & (st["drop_s"] > visible_end)
        out[cut_mask] = 0.0

    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
