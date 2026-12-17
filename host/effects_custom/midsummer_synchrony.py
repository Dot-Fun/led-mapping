"""Midsummer Synchrony: a living swarm of synchronous fireflies for tree-evening.

The show is not scripted color choreography. It is a small physical simulation:
each firefly is a phase oscillator (spatial Kuramoto model) that blinks on its own
clock and pulls on the clocks of its 3D neighbors. Coupling rises and falls over a
~150 s night, so the installation goes from random sparks, to flash waves that roll
through the space, to the whole scene flashing as one, and back.

- Dusk (0-25%): moonlit ripples spread from the Bell Tent and run down the drapes.
  Fireflies wake one by one, fly slow loops, and blink with no order. Each flash lifts
  in a J-stroke and leaves a short light trail.
- Kindling (25-55%): coupling rises. Neighbors lock first, so flashes travel as waves
  through the 88 willow drapes, across the Bell Tent, and up the stairway.
- Synchrony (55-80%): near-global lock. The swarm flashes in bursts of six with pauses,
  as real Photinus carolinus do. Each burst rolls outward from a leader landmark (tent
  halo, stair top, tree, Art Space, or a drape), and flashes leave warm embers that fade
  through the pauses. The first flash of every burst pours light down each drape, flares
  the halo, climbs the stairs, blooms the tree crown, and sends a moon-shell outward.
- Release (80-100%): coupling drops and noise rises. The swarm scatters, and dew drops
  slide down the drapes and ripple across the ground where they land.

The Art Space ribbon is too dense for 3D glow, so its fireflies glide along the strand.
The live order parameter r (how in-sync the swarm is) warms the palette from cool
moonlight toward gold.
"""
from __future__ import annotations

from typing import Any

import numpy as np

NAME = "Midsummer Synchrony"
DESCRIPTION = (
    "A living swarm of synchronous fireflies: random sparks kindle into 3D flash waves "
    "and lock into scene-wide bursts that pour down the willow drapes, ring the Bell Tent "
    "halo, and release into moonlit dew."
)
DEFAULTS = {
    "speed": 1.0,
    "swarm": 0.75,
    "sync": 0.85,
    "moonlight": 0.45,
    "dew": 0.6,
    "cycle_offset": 0.0,
}

CYCLE_S = 150.0
MAX_FLIES = 200
FLASH_PERIOD_S = 1.6
BURST_ON, BURST_LEN = 6, 9  # six flashes, then three dark periods
MAX_DROPS = 24
MAX_RIPPLES = 16
MAX_EVENTS = 4

_CANOPY_TOKENS = ("perl4", "ammo6", "ammo8", "ammo4")

_C_FIREFLY = np.array([0.62, 1.00, 0.06], dtype=np.float32)
_C_EMBER_GOLD = np.array([1.00, 0.66, 0.10], dtype=np.float32)
_C_CORE = np.array([1.00, 0.95, 0.70], dtype=np.float32)
_C_DEEP_WATER = np.array([0.00, 0.045, 0.16], dtype=np.float32)
_C_CAUSTIC = np.array([0.20, 0.55, 1.00], dtype=np.float32)
_C_MOON = np.array([0.70, 0.85, 1.00], dtype=np.float32)
_C_DEW = np.array([0.55, 0.95, 1.00], dtype=np.float32)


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


def _smoothstep(e0: float, e1: float, x: Any) -> Any:
    v = np.clip((np.asarray(x, dtype=np.float32) - e0) / (e1 - e0), 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def _finalize_rgb(rgb_f32: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Return float32 [0..255] when the dithering pipeline asks for it, else uint8."""
    clipped = np.clip(rgb_f32, 0.0, 255.0)
    if params.get("_float32"):
        return clipped.astype(np.float32, copy=False)
    return np.rint(clipped).astype(np.uint8)


def coupling_schedule(u: float, sync: float) -> tuple[float, float]:
    """Return (coupling K, phase-noise amplitude) at cycle position u in [0, 1)."""
    # Plateau just above critical coupling (u 0.42-0.52) so partial clusters roll as waves before full lock.
    ramp = 0.45 * _smoothstep(0.25, 0.42, u) + 0.55 * _smoothstep(0.52, 0.64, u)
    k = 2.2 * (sync / 0.85) * ramp * (1.0 - _smoothstep(0.80, 0.88, u))
    noise = 0.15 + 1.6 * _smoothstep(0.80, 0.86, u) * (1.0 - _smoothstep(0.93, 0.99, u))
    return float(k), float(noise)


def _build_topology(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    """Find the willow drapes and Bell Tent halo, and seed the firefly swarm."""
    n = len(xyz)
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
                y_raw = xyz[local, 1].astype(np.float32)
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
                    drop_xz.append((float(np.median(xyz[seg, 0])), float(np.median(xyz[seg, 2]))))
        elif ("ammo15" in cname or "belle tent" in cname or "bell tent" in cname) and len(buses) >= 2:
            # Bus 1 tail [635..) is the circular Bell Tent halo ring (same split as Seraphim Cathedral).
            b0, b1 = int(buses[0]), int(buses[1])
            ring_start = 635 if b1 >= 600 else max(20, b1 - max(40, int(round(b1 * 0.153))))
            ring_mask[idxs[(c_lidx - b0) >= ring_start]] = True
        elif ("art space" in cname or "tuirya" in cname) and len(idxs) >= 20:
            art_mask[idxs] = True
        elif "stair" in cname:
            # Bus 0 is the indoor evergreen tree, bus 1 the stairway (same split as Seraphim Cathedral).
            if len(buses) >= 2:
                tree_mask[idxs[c_lidx < int(buses[0])]] = True
                stair_mask[idxs[c_lidx >= int(buses[0])]] = True
            else:
                stair_mask[idxs] = True

    pts = xyz.astype(np.float32)
    if ring_mask.any():
        halo_center = pts[ring_mask].mean(axis=0)
    else:
        halo_center = np.array(
            [np.median(pts[:, 0]), np.percentile(pts[:, 1], 10), np.percentile(pts[:, 2], 15)],
            dtype=np.float32,
        )
    y_lo, y_hi = float(np.percentile(pts[:, 1], 2)), float(np.percentile(pts[:, 1], 98))
    y01 = np.clip((pts[:, 1] - y_lo) / max(0.25, y_hi - y_lo), 0.0, 1.0).astype(np.float32)
    scene_span = max(0.5, float(np.linalg.norm(np.ptp(pts, axis=0))))

    # Art Space is a dense ribbon: 3D glow would light it as one blob, so it gets its own 1D strand pass.
    art_idxs = np.flatnonzero(art_mask)
    art_idxs = art_idxs[np.argsort(led_indices[art_idxs])]
    stair_idxs = np.flatnonzero(stair_mask)
    stair_u = _norm_01(pts[stair_idxs, 1]) if len(stair_idxs) else np.zeros(0, dtype=np.float32)
    tree_idxs = np.flatnonzero(tree_mask)
    tree_y01 = _norm_01(pts[tree_idxs, 1]) if len(tree_idxs) else np.zeros(0, dtype=np.float32)

    # Flash-sweep leaders: the synchronized flash starts from one landmark per burst and rolls outward.
    leaders = [halo_center]
    if len(stair_idxs):
        leaders.append(pts[stair_idxs[np.argmax(pts[stair_idxs, 1])]])
    if len(tree_idxs):
        leaders.append(pts[tree_idxs].mean(axis=0))
    if len(art_idxs):
        leaders.append(pts[art_idxs].mean(axis=0))
    for k in range(min(3, len(drop_xz))):
        dx, dz = drop_xz[(k * 37) % len(drop_xz)]
        leaders.append(np.array([dx, y_lo, dz], dtype=np.float32))

    # Firefly homes: sample 10 cm voxels, not LEDs, so dense clusters (Art Space) don't hog the swarm.
    rng = np.random.default_rng(20260621)
    vox = np.unique(np.floor(pts / 0.10).astype(np.int32), axis=0)
    centers = (vox.astype(np.float32) + 0.5) * 0.10
    pick = rng.choice(len(centers), size=MAX_FLIES, replace=len(centers) < MAX_FLIES)
    # Snap each home to its nearest LED so fireflies sit on the strands, not in empty voxel corners.
    d2 = ((centers[pick][:, None, :] - pts[None, ::max(1, n // 2000), :]) ** 2).sum(-1)
    homes = pts[::max(1, n // 2000)][np.argmin(d2, axis=1)]
    rng.shuffle(homes)

    hd2 = ((homes[:, None, :] - homes[None, :, :]) ** 2).sum(-1)
    w = (np.exp(-hd2 / (2.0 * 0.6**2)) + 0.02).astype(np.float32)
    np.fill_diagonal(w, 0.0)

    drop_xz_arr = np.array(drop_xz, dtype=np.float32).reshape(-1, 2)
    art_flies = (
        np.argsort(((homes - pts[art_idxs].mean(axis=0)) ** 2).sum(axis=1))[:5]
        if len(art_idxs)
        else np.zeros(0, dtype=np.int64)
    )
    hx = pts[:, [0, 2]] - halo_center[[0, 2]][None, :]

    # Shrink firefly glow where LEDs are packed tight (hedgerow) so one firefly reads as a point, not a patch.
    pts_sq = (pts**2).sum(axis=1)
    count = np.zeros(n, dtype=np.float32)
    for c0 in range(0, n, 512):
        blk = pts_sq[c0 : c0 + 512, None] + pts_sq[None, :] - 2.0 * (pts[c0 : c0 + 512] @ pts.T)
        count[c0 : c0 + 512] = (blk < 0.06**2).sum(axis=1)
    sigma = 0.021 * np.clip(np.sqrt(np.median(count) / np.maximum(count, 1.0)), 0.32, 1.0)
    return {
        "ver": 3,
        "n": n,
        "pts": pts,
        "pts_sq": pts_sq,
        "inv_2s2": (1.0 / (2.0 * sigma**2)).astype(np.float32),
        "y01": y01,
        "drop_id": drop_id,
        "drop_s": drop_s,
        "drop_xz": drop_xz_arr,
        "num_drops": len(drop_xz),
        "canopy": drop_id >= 0,
        "ring": ring_mask,
        "halo_xz": np.sqrt((hx**2).sum(axis=1)).astype(np.float32),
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
        "trail": np.zeros((n, 3), dtype=np.float32),
        "ember": np.zeros((n, 3), dtype=np.float32),
        "scene_span": scene_span,
        "homes": homes.astype(np.float32),
        "w": w,
        "w_row": w.sum(axis=1),
        "omega": (2.0 * np.pi / FLASH_PERIOD_S * rng.uniform(0.85, 1.15, MAX_FLIES)).astype(np.float32),
        "theta": rng.uniform(0.0, 2.0 * np.pi, MAX_FLIES).astype(np.float32),
        "drift_f": rng.uniform(0.10, 0.28, (MAX_FLIES, 3)).astype(np.float32),
        "drift_p": rng.uniform(0.0, 2.0 * np.pi, (MAX_FLIES, 3)).astype(np.float32),
        "tint": rng.uniform(0.0, 1.0, MAX_FLIES).astype(np.float32),
        "wake_u": rng.uniform(0.01, 0.20, MAX_FLIES).astype(np.float32),
        "sleep_u": rng.uniform(0.92, 0.975, MAX_FLIES).astype(np.float32),
        "rng": rng,
        "psi_prev": 0.0,
        "flash_count": 0,
        "events": [],  # start times of burst-opening cascades
        "drops": [],  # (drape index, start time)
        "ripples": [],  # (x, z, start time)
        "r": 0.0,
        "last_t": None,
    }


def _flash_pulse(theta: np.ndarray) -> np.ndarray:
    """Firefly flash shape over one phase period: fast rise, slower exponential decay."""
    p = np.mod(theta, 2.0 * np.pi) / (2.0 * np.pi)
    return np.where(p < 0.04, p / 0.04, np.exp(-(p - 0.04) / 0.07)).astype(np.float32)


def _step_swarm(st: dict[str, Any], dt: float, k: float, noise: float, active: int) -> None:
    """Advance the spatial Kuramoto swarm by dt seconds."""
    theta = st["theta"]
    rng = st["rng"]
    steps = max(1, int(np.ceil(dt / 0.04)))
    h = dt / steps
    for _ in range(steps):
        s, c = np.sin(theta), np.cos(theta)
        pull = (c * (st["w"] @ s) - s * (st["w"] @ c)) / st["w_row"]
        theta = theta + h * (st["omega"] + k * pull)
        theta = theta + noise * np.sqrt(h) * rng.standard_normal(MAX_FLIES).astype(np.float32)
    st["theta"] = np.mod(theta, 2.0 * np.pi).astype(np.float32)
    z = np.exp(1j * st["theta"][:active].astype(np.float64)).mean()
    st["r"] = float(abs(z))
    st["psi"] = float(np.angle(z))


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any) -> np.ndarray:
    n = len(xyz)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if params.get("_float32") else np.uint8)

    st = ctx.state
    if st.get("ver") != 3 or st.get("n") != n or "theta" not in st or (st.get("last_t") is not None and t < st["last_t"] - 1e-6):
        st.clear()
        st.update(_build_topology(xyz, ctx))
    dt = float(np.clip(getattr(ctx, "dt", 0.033), 0.0, 0.10))
    if st["last_t"] is None:
        dt = 0.0
    st["last_t"] = t

    swarm = float(np.clip(params.get("swarm", 0.75), 0.0, 1.0))
    sync = float(np.clip(params.get("sync", 0.85), 0.0, 1.0))
    moonlight = float(np.clip(params.get("moonlight", 0.45), 0.0, 1.0))
    dew = float(np.clip(params.get("dew", 0.6), 0.0, 1.0))
    u = float(np.mod(t / CYCLE_S + float(params.get("cycle_offset", 0.0)), 1.0))

    active = int(round(MAX_FLIES * (0.35 + 0.65 * swarm)))
    k, noise = coupling_schedule(u, sync)
    _step_swarm(st, dt, k, noise, active)
    r = st["r"]
    lock = float(_smoothstep(0.62, 0.90, r))

    # Mean-field flash: count swarm flashes to gate bursts and fire the big cascade events.
    psi = st["psi"]
    if st["psi_prev"] < 0.0 <= psi and psi - st["psi_prev"] < np.pi:
        st["flash_count"] += 1
        phase_in_burst = st["flash_count"] % BURST_LEN
        if lock > 0.5 and phase_in_burst == 0:
            st["events"] = (st["events"] + [t])[-MAX_EVENTS:]
        if phase_in_burst == BURST_ON + 1:
            # Pick the next burst's leader during the dark pause so no flash jumps mid-sweep.
            st["leader"] = int(st["rng"].integers(len(st["leaders"])))
    st["psi_prev"] = psi
    burst_on = 1.0 if (st["flash_count"] % BURST_LEN) < BURST_ON else 0.0
    gate = 1.0 - lock * (1.0 - burst_on)

    pts, y01 = st["pts"], st["y01"]
    leader = st["leaders"][st["leader"]]
    span = st["scene_span"]
    rgb = np.zeros((n, 3), dtype=np.float32)

    # ── Moonlit pool: rings spread from the Bell Tent and cross a drifting swell; filaments where they cancel ──
    x, z = pts[:, 0] + 0.35 * pts[:, 1], pts[:, 2] - 0.25 * pts[:, 1]
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, tide, glint = params.get("_music_tail", (0.0, 0.0, 0.0))
    # A ring leaves the bell tent, crossing the slower swell near the shore.
    ripple = beat + (echo - beat) * np.minimum(2.0 * st["halo_xz"] / span, 1.0)
    wave = (
        np.sin(7.5 * st["halo_xz"] - 0.9 * t - 0.8 * ripple)
        + np.sin(3.1 * x + 1.7 * z - 0.55 * t - 0.66 * tide)
        + np.sin(-2.4 * x + 2.9 * z + 0.47 * t + 1.3)
    )
    bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    filament = 1.0 / (1.0 + (9.0 - 1.2 * bass) * wave * wave)
    # Moonlight runs slowly down each drape like water on silk.
    silk = np.where(st["canopy"], 0.5 + 0.5 * np.sin(9.0 * st["drop_s"] - 1.3 * t + st["drop_id"] * 1.7 - 0.65 * glint), 0.5)
    moon_level = moonlight * (1.0 + 0.08 * mid) * (1.0 - 0.35 * lock) * (0.55 + 0.45 * y01) * (0.75 + 0.5 * silk)
    moon_tint = _C_DEEP_WATER + (_C_EMBER_GOLD * 0.05 - _C_DEEP_WATER * 0.2) * lock
    rgb += moon_level[:, None] * (moon_tint[None, :] + _C_CAUSTIC[None, :] * (0.32 * filament)[:, None])

    # ── Fireflies: each flies a slow loop and lifts in a J-stroke while lit; trails persist in a decay buffer ──
    # Synchronized flashes are delayed by distance from this burst's leader, so unison rolls through the space.
    sweep = lock * 2.0 * np.pi * 0.45 * np.linalg.norm(st["homes"] - leader[None, :], axis=1) / span
    theta_r = st["theta"] - sweep.astype(np.float32)
    alive = _smoothstep(0.0, 0.02, u - st["wake_u"]) * (1.0 - _smoothstep(0.0, 0.02, u - st["sleep_u"]))
    pulse = _flash_pulse(theta_r) * alive * gate
    pulse[active:] = 0.0
    fly_light = np.zeros((n, 3), dtype=np.float32)
    lit = np.flatnonzero(pulse > 0.01)
    if len(lit):
        p_frac = np.mod(theta_r[lit], 2.0 * np.pi) / (2.0 * np.pi)
        drift = 0.09 * np.sin(st["drift_f"][lit] * t * 2.0 * np.pi + st["drift_p"][lit])
        drift[:, 1] += 0.22 * np.minimum(p_frac, 0.22) + 0.06 * swell  # J-stroke: compact lift while glowing
        flies = st["homes"][lit] + drift
        rows = st["fly_rows"]
        fp = pts[rows]
        d2 = st["pts_sq"][rows][:, None] + (flies**2).sum(axis=1)[None, :] - 2.0 * (fp @ flies.T)
        d2 = np.maximum(d2, 0.0)
        d2_min = d2.min(axis=0, keepdims=True)
        d2_rel = np.maximum(d2 - np.float32(0.94) * d2_min, 0.0)
        reach = np.exp(-d2_min * np.float32(1.0 / (2.0 * 0.11 * 0.11))).astype(np.float32)
        raw_glow = (np.exp(-d2_rel * st["inv_2s2"][rows][:, None]) * reach).astype(np.float32)
        g = np.clip((raw_glow - np.float32(0.07)) / np.float32(0.93), 0.0, 1.0)
        glow = (g * g).astype(np.float32)
        warm = np.clip(0.15 + 0.6 * r * r + 0.25 * st["tint"][lit], 0.0, 1.0)
        fly_col = _C_FIREFLY[None, :] * (1.0 - warm[:, None]) + _C_EMBER_GOLD[None, :] * warm[:, None]
        fly_light[rows] = glow @ (fly_col * pulse[lit][:, None] * (1.55 + 0.95 * swarm))

    # Art Space ribbon: its nearest fireflies glide along the strand itself instead of lighting it as a blob.
    art = st["art_idxs"]
    if len(art):
        af = st["art_flies"]
        pos = 0.5 + 0.48 * np.sin(t * (0.21 + 0.05 * np.arange(len(af))) + 1.9 * np.arange(len(af)))
        beads = np.exp(-(((st["art_u"][:, None] - pos[None, :]) / 0.014) ** 2)) ** 1.5
        fly_light[art] = (beads @ pulse[af])[:, None] * ((_C_FIREFLY * (1.0 - r) + _C_EMBER_GOLD * r) * 1.85)[None, :]

    decay = np.float32(np.exp(-dt / (0.11 + 0.22 * lock + 0.09 * treble)))
    trail = np.maximum(st["trail"] * decay, fly_light)
    st["trail"] = trail
    # Synchronized flashes leave warm embers that fade over seconds, so the pauses glow instead of going black.
    ember_src = fly_light * np.clip(fly_light.max(axis=1, keepdims=True), 0.0, 1.0) * np.float32(0.24 * lock)
    ember = np.maximum(st["ember"] * np.float32(np.exp(-dt / 1.5)), ember_src)
    st["ember"] = ember
    heat = np.clip(trail.max(axis=1) - 0.35, 0.0, 1.0)
    rgb += trail + ember + _C_CORE[None, :] * (heat * 1.10)[:, None]

    # ── Burst-opening events: canopy cascade, halo flare, stair climb, tree crown, and a moon-shell from the leader ──
    st["events"] = [e for e in st["events"] if t - e < 4.0]
    leader_dist = np.linalg.norm(pts - leader[None, :], axis=1)
    for e in st["events"]:
        age = t - e
        canopy = st["canopy"]
        front = age * 1.7
        s = st["drop_s"][canopy]
        head = np.exp(-(((s - front) / 0.07) ** 2))
        tail = np.where(s < front, np.exp(-(front - s) / 0.25), 0.0) * 0.45
        col = _C_EMBER_GOLD * 0.6 + _C_CORE * 0.4
        rgb[canopy] += col[None, :] * ((head + tail) * np.exp(-age / 1.4))[:, None]

        rgb[st["ring"]] += _C_CORE[None, :] * (1.1 * np.exp(-age / 0.5))

        if len(st["stair_idxs"]):
            climb = age * 0.8
            step = np.exp(-(((st["stair_u"] - climb) / 0.06) ** 2)) + np.where(
                st["stair_u"] < climb, 0.3 * np.exp(-(climb - st["stair_u"]) / 0.3), 0.0
            )
            rgb[st["stair_idxs"]] += _C_CORE[None, :] * (0.9 * step * np.exp(-age / 2.0))[:, None]
        if len(st["tree_idxs"]):
            crown = np.exp(-(((1.0 - st["tree_y01"]) / 0.18) ** 2))
            bloom = float(_smoothstep(0.9, 1.4, age)) * np.exp(-max(0.0, age - 1.4) / 1.0)
            rgb[st["tree_idxs"]] += _C_CORE[None, :] * (1.2 * crown * bloom)[:, None]

        radius = age * 0.55 * span
        shell = np.exp(-(((leader_dist - radius) / (0.04 * span)) ** 2))
        rgb += _C_MOON[None, :] * (0.55 * shell * np.exp(-age / 2.2))[:, None]

    # Halo ring answers every synchronized flash softly.
    if st["ring"].any() and lock > 0.0:
        hp = float(_flash_pulse(np.array([psi]))[0]) * lock * gate * 0.35
        rgb[st["ring"]] += _C_EMBER_GOLD[None, :] * hp

    # ── Dew drops slide down drapes with gravity; landing sends a ripple across the ground ──
    if st["num_drops"] and dew > 0.0:
        rate = dew * (0.5 + 4.0 * _smoothstep(0.80, 0.86, u) * (1.0 - _smoothstep(0.97, 1.0, u)))
        rate *= 1.0 - 0.8 * lock
        rng = st["rng"]
        if len(st["drops"]) < MAX_DROPS and rng.random() < rate * dt:
            st["drops"].append((int(rng.integers(st["num_drops"])), t))
        keep = []
        for di, t0 in st["drops"]:
            pos = 0.5 * 2.2 * (t - t0) ** 2
            if pos >= 1.0:
                bx, bz = st["drop_xz"][di]
                st["ripples"] = (st["ripples"] + [(float(bx), float(bz), t)])[-MAX_RIPPLES:]
                continue
            keep.append((di, t0))
            sel = st["drop_id"] == di
            s = st["drop_s"][sel]
            bead = np.exp(-(((s - pos) / 0.035) ** 2)) + np.where(s < pos, np.exp(-(pos - s) / 0.10), 0.0) * 0.3
            rgb[sel] += _C_DEW[None, :] * (0.9 * bead)[:, None]
        st["drops"] = keep

        st["ripples"] = [rp for rp in st["ripples"] if t - rp[2] < 2.5]
        if st["ripples"]:
            low = np.exp(-2.5 * y01)
            for bx, bz, t0 in st["ripples"]:
                age = t - t0
                dist = np.sqrt((pts[:, 0] - bx) ** 2 + (pts[:, 2] - bz) ** 2)
                ring_band = np.exp(-(((dist - 0.9 * age) / 0.05) ** 2)) * np.exp(-age / 0.9)
                rgb += _C_DEW[None, :] * (0.4 * ring_band * low)[:, None]

    # Chroma-preserving roll-off, then a mild gamma so dim water stays deep.
    peak = rgb.max(axis=1, keepdims=True)
    rgb = rgb * np.where(peak > 1e-5, (peak / (1.0 + 0.35 * peak)) / np.maximum(peak, 1e-5), 1.0)
    rgb = np.power(np.clip(rgb * 1.3, 0.0, 1.0), 1.1) * np.float32(255.0)
    return _finalize_rgb(rgb, params)
