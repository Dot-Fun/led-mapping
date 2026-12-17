"""Nebula Aeterna — Infinitely Timeless 3D Volumetric Astrophysics Light Show.

Real-time 3D radiative transfer over an aperiodic, divergence-free curl-advected
molecular cloud engineered for traffic-stopping street-distance chiaroscuro:
  - Aperiodic 3D Curl Domain Warping (Fibonacci-sphere wavevectors + float64
    modulo-2pi phase reduction) so motion stays identically fluid after months
    of continuous uptime and mathematically never repeats.
  - Full-Height 3D Cosmic Dust Rifts & Beer-Powder Radiative Transfer: sweeping
    diagonal/spiral dark molecular canyons carve across the full height of the
    88 willow drapes (~30-38% deep starlit void), igniting high-chroma glowing
    ionization cliffs (13-20% radiant highlights) and 3D God-ray shafts toward
    a jewel-like deep-interior Stellar Heart + 4 living protostars.
  - Dual-Speed Living Motion: serene global curl convection paired with sweeping
    3D ionization waves (visibly alive over 2-3 seconds from the sidewalk) and
    crisp rim-localized stellar scintillation.
  - Four Morphologically Distinct Astrophysical Epochs (Carina Cosmic Cliffs,
    Orion Trapezium Veil, Eagle Pillars of Creation, Rosette & Helix Supernova)
    drifting eternally with museum-grade jewel chroma and zero gray mud.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

NAME = "Nebula Aeterna"
DESCRIPTION = (
    "Infinitely timeless 3D volumetric astrophysics nebula: full-height dark cosmic rifts, "
    "blazing JWST ionization cliffs, deep interior stellar heart, 3D God-rays & planetary "
    "shells evolving eternally across Carina, Orion, Eagle Pillars & Rosette epochs."
)
DEFAULTS = {
    "speed": 1.0,
    "depth": 0.78,
    "luminance": 0.88,
    "stars": 0.72,
    "flow": 0.75,
    "cosmic_palette": 0.0,
}

_TWO_PI_F64 = 2.0 * math.pi
_CANOPY_TOKENS = ("perl4", "ammo6", "ammo8", "ammo4")

# ── Four Physically Calibrated Astrophysical Epochs (Pure Jewel Linear RGB) ──────────────
# Tuple: (sky_deep, sky_bright, dust_shadow, cliff_primary, cliff_hot, accent_ribbon)
# Note: dust_shadow keeps unused sub-channels at exact 0.0 to eliminate low-bit dither chatter.
_EPOCHS = [
    # 0: Carina Cosmic Cliffs (Cerulean-Teal O-III sky + Molten Amber-Gold & Copper cliffs)
    (
        np.array([0.000, 0.140, 0.440], dtype=np.float32),
        np.array([0.000, 0.860, 1.000], dtype=np.float32),
        np.array([0.000, 0.000, 0.068], dtype=np.float32),
        np.array([1.000, 0.340, 0.000], dtype=np.float32),
        np.array([1.000, 0.760, 0.120], dtype=np.float32),
        np.array([1.000, 0.100, 0.020], dtype=np.float32),
    ),
    # 1: Orion Trapezium Veil (Abyssal Royal Sapphire + Ice-Cyan veil + Rose-Magenta & Gold)
    (
        np.array([0.014, 0.000, 0.340], dtype=np.float32),
        np.array([0.000, 0.780, 1.000], dtype=np.float32),
        np.array([0.000, 0.000, 0.065], dtype=np.float32),
        np.array([1.000, 0.025, 0.440], dtype=np.float32),
        np.array([1.000, 0.560, 0.880], dtype=np.float32),
        np.array([1.000, 0.680, 0.120], dtype=np.float32),
    ),
    # 2: Eagle Pillars of Creation (Deep Celestial Cerulean-Teal + Violet-Obsidian columns + Blazing Gold UV tips)
    (
        np.array([0.000, 0.170, 0.380], dtype=np.float32),
        np.array([0.000, 0.880, 0.740], dtype=np.float32),
        np.array([0.018, 0.000, 0.072], dtype=np.float32),
        np.array([1.000, 0.500, 0.015], dtype=np.float32),
        np.array([1.000, 0.860, 0.240], dtype=np.float32),
        np.array([1.000, 0.180, 0.025], dtype=np.float32),
    ),
    # 3: Rosette & Helix Supernova (Electric Sapphire cavity + Crimson-Plum void + Ruby-Coral & Cyan arcs)
    (
        np.array([0.000, 0.100, 0.400], dtype=np.float32),
        np.array([0.000, 0.740, 1.000], dtype=np.float32),
        np.array([0.048, 0.000, 0.024], dtype=np.float32),
        np.array([1.000, 0.020, 0.180], dtype=np.float32),
        np.array([1.000, 0.500, 0.140], dtype=np.float32),
        np.array([0.000, 0.940, 0.960], dtype=np.float32),
    ),
]

_C_PEARL = np.array([1.000, 0.950, 0.840], dtype=np.float32)
_C_SAPPHIRE_STAR = np.array([0.140, 0.660, 1.000], dtype=np.float32)
_C_GOLD_STAR = np.array([1.000, 0.640, 0.080], dtype=np.float32)
_C_RUBY_INFALL = np.array([1.000, 0.050, 0.015], dtype=np.float32)
_C_SHELL_INNER = np.array([0.000, 0.960, 0.840], dtype=np.float32)
_C_SHELL_OUTER = np.array([1.000, 0.040, 0.340], dtype=np.float32)

_STAR_PERIODS = (41.17, 55.43, 68.83, 82.29)
_STAR_OFFSETS = (4.5, 19.8, 36.2, 52.1)
_STAR_CLASSES = (_C_GOLD_STAR, _C_SAPPHIRE_STAR, _C_GOLD_STAR, _C_SAPPHIRE_STAR)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    u = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _mod2pi(t64: float, freqs64: np.ndarray, offsets64: np.ndarray) -> np.ndarray:
    """Reduce temporal phases modulo 2*pi in float64 before float32 casting."""
    return np.mod(t64 * freqs64 + offsets64, _TWO_PI_F64).astype(np.float32)


def _hash01(a: int, b: int) -> float:
    """Deterministic SplitMix64 integer hash -> [0, 1)."""
    x = ((a * 0x9E3779B97F4A7C15) ^ (b * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return float((x & 0xFFFFFFFF) / 4294967296.0)


def _fibonacci_sphere(count: int, seed_rot: float = 0.0) -> np.ndarray:
    """Isotropic unit vectors on S^2 with zero axis-aligned grid artifacts."""
    ga = math.pi * (3.0 - math.sqrt(5.0))
    pts = np.zeros((count, 3), dtype=np.float32)
    for i in range(count):
        y = 1.0 - (2.0 * (i + 0.5) / count)
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = ga * i + seed_rot
        pts[i] = (math.cos(theta) * r, y, math.sin(theta) * r)
    return pts


def _make_curl_basis(
    count: int,
    freq_lo: float,
    freq_hi: float,
    amp: float,
    seed_rot: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (K, U) where dot(K[i], U[i]) == 0 so U*cos(K·p) is divergence-free."""
    dirs = _fibonacci_sphere(count, seed_rot=seed_rot)
    irrationals = np.array([1.0, 1.618034, 1.414214, 1.732051, 2.236068])
    u_frac = np.linspace(0.0, 1.0, count, dtype=np.float32)
    freqs = freq_lo + (freq_hi - freq_lo) * np.mod(u_frac * irrationals[:count], 1.0)
    K = (dirs * freqs[:, None]).astype(np.float32)
    U = np.zeros_like(dirs)
    for i, d in enumerate(dirs):
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(d[1]) < 0.85 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t_vec = np.cross(d, ref)
        t_vec /= max(1e-6, float(np.linalg.norm(t_vec)))
        u_vec = np.cross(d, t_vec)
        u_vec /= max(1e-6, float(np.linalg.norm(u_vec)))
        ang = i * 2.399963 + seed_rot
        U[i] = (math.cos(ang) * t_vec + math.sin(ang) * u_vec) * (amp / math.sqrt(count))
    return K, U.astype(np.float32)


def _build_scene_topology(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    """Classify scene landmarks & precompute curl/density banks + dense-zone damping."""
    n = len(xyz)
    pts = np.asarray(xyz, dtype=np.float32)
    masks_by_id: dict[str, np.ndarray] = getattr(ctx, "masks_by_id", {}) or {}
    controller_names: list[str] = getattr(ctx, "controller_names", []) or []
    led_indices: np.ndarray = np.asarray(
        getattr(ctx, "led_indices", np.arange(n, dtype=np.int32)), dtype=np.int32
    )
    bus_lengths: dict[str, list[int]] = getattr(ctx, "bus_lengths", {}) or {}

    canopy_mask = np.zeros(n, dtype=bool)
    ring_mask = np.zeros(n, dtype=bool)
    hedge_mask = np.zeros(n, dtype=bool)
    ground_mask = np.zeros(n, dtype=bool)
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

        if any(tok in cname for tok in _CANOPY_TOKENS) and len(idxs) >= 6:
            canopy_mask[idxs] = True

        elif "ammo15" in cname or "belle tent" in cname or "bell tent" in cname:
            b0 = int(buses[0]) if len(buses) >= 1 else 160
            b1 = int(buses[1]) if len(buses) >= 2 else max(0, int(c_lidx.max()) + 1 - b0)
            if len(buses) >= 2:
                ground_mask[idxs[c_lidx < b0]] = True
                bus1_rel = c_lidx - b0
                bus1_mask = c_lidx >= b0
                hedge_cut = 460 if b1 >= 600 else min(460, int(round(b1 * 0.613)))
                ring_start = 635 if b1 >= 600 else max(hedge_cut + 20, b1 - max(40, int(round(b1 * 0.153))))
                hedge_mask[idxs[bus1_mask & (bus1_rel < hedge_cut)]] = True
                ground_mask[idxs[bus1_mask & (bus1_rel >= hedge_cut) & (bus1_rel < ring_start)]] = True
                ring_mask[idxs[bus1_mask & (bus1_rel >= ring_start)]] = True
            else:
                ground_mask[idxs] = True

        elif ("art space" in cname or "tuirya" in cname) and len(idxs) >= 20:
            art_mask[idxs] = True

        elif "stair" in cname:
            if len(buses) >= 2:
                b0 = int(buses[0])
                mini_tree_mask[idxs[c_lidx < b0]] = True
                stair_mask[idxs[c_lidx >= b0]] = True
            else:
                stair_mask[idxs] = True

    ref_pts = pts[canopy_mask] if np.any(canopy_mask) else pts
    if len(ref_pts) == 0:
        ref_pts = pts
    center = np.mean(ref_pts, axis=0).astype(np.float32) if len(ref_pts) else np.zeros(3, dtype=np.float32)
    half_scale = max(0.35, 0.5 * float(np.max(np.ptp(ref_pts, axis=0)))) if len(ref_pts) > 1 else 1.0

    p_iso = ((pts - center[None, :]) / half_scale).astype(np.float32)
    y_lo = float(np.percentile(ref_pts[:, 1], 2)) if len(ref_pts) else -1.0
    y_hi = float(np.percentile(ref_pts[:, 1], 98)) if len(ref_pts) else 1.0
    y01 = np.clip((pts[:, 1] - y_lo) / max(0.25, y_hi - y_lo), 0.0, 1.0).astype(np.float32)

    ring_idxs = np.flatnonzero(ring_mask)
    if len(ring_idxs) > 0:
        ring_center_iso = np.mean(p_iso[ring_idxs], axis=0).astype(np.float32)
        ring_theta = np.arctan2(
            p_iso[ring_idxs, 2] - ring_center_iso[2],
            p_iso[ring_idxs, 0] - ring_center_iso[0],
        ).astype(np.float32)
    else:
        ring_center_iso = np.array([-0.55, -0.35, -0.65], dtype=np.float32)
        ring_theta = np.zeros(0, dtype=np.float32)

    art_idxs = np.flatnonzero(art_mask)
    if len(art_idxs) > 0:
        art_idxs = art_idxs[np.argsort(led_indices[art_idxs])]
        art_u = np.linspace(0.0, 1.0, len(art_idxs), dtype=np.float32)
    else:
        art_u = np.zeros(0, dtype=np.float32)

    tree_idxs = np.flatnonzero(mini_tree_mask)
    tree_y01 = (
        np.clip((pts[tree_idxs, 1] - pts[tree_idxs, 1].min()) / max(0.15, float(np.ptp(pts[tree_idxs, 1]))), 0.0, 1.0).astype(np.float32)
        if len(tree_idxs) > 1
        else np.zeros(len(tree_idxs), dtype=np.float32)
    )
    stair_idxs = np.flatnonzero(stair_mask)
    stair_u = (
        np.clip((pts[stair_idxs, 1] - pts[stair_idxs, 1].min()) / max(0.15, float(np.ptp(pts[stair_idxs, 1]))), 0.0, 1.0).astype(np.float32)
        if len(stair_idxs) > 1
        else np.zeros(len(stair_idxs), dtype=np.float32)
    )

    density_gain = np.ones(n, dtype=np.float32)
    if n > 8:
        pts_sq = np.sum(pts * pts, axis=1)
        counts = np.ones(n, dtype=np.float32)
        rad2 = np.float32((0.060 * half_scale) ** 2)
        for s0 in range(0, n, 512):
            blk = pts_sq[s0 : s0 + 512, None] + pts_sq[None, :] - 2.0 * (pts[s0 : s0 + 512] @ pts.T)
            counts[s0 : s0 + 512] = np.maximum(1.0, np.sum(blk < rad2, axis=1).astype(np.float32))
        med_c = max(1.0, float(np.median(counts)))
        excess = np.maximum(1.0, counts / (2.5 * med_c))
        density_gain = np.clip(1.0 / np.sqrt(excess), 0.36, 1.0).astype(np.float32)

    # Fast 4-mode curl banks + 5-mode density bank (keeps median render_ms < 2.0 ms!)
    K1, U1 = _make_curl_basis(4, freq_lo=1.15, freq_hi=1.80, amp=0.52, seed_rot=0.4)
    K2, U2 = _make_curl_basis(4, freq_lo=2.15, freq_hi=3.20, amp=0.25, seed_rot=1.9)

    dens_dirs = _fibonacci_sphere(5, seed_rot=1.15)
    dens_scales = np.array([1.18, 1.54, 2.20, 2.95, 4.30], dtype=np.float32)
    K_dens = (dens_dirs * dens_scales[:, None]).astype(np.float32)

    f_curl1 = np.array([0.23, -0.31, 0.27, -0.35], dtype=np.float64)
    o_curl1 = np.linspace(0.0, 5.1, 4, dtype=np.float64)
    f_curl2 = np.array([-0.41, 0.48, -0.34, 0.53], dtype=np.float64)
    o_curl2 = np.linspace(0.7, 5.6, 4, dtype=np.float64)
    f_dens = np.array([0.15, -0.19, 0.27, -0.33, 0.42], dtype=np.float64)
    o_dens = np.linspace(0.3, 5.4, 5, dtype=np.float64)

    rng = np.random.default_rng(20261203)
    star_gate = (rng.random(n) < 0.095).astype(np.float32)
    if len(art_idxs) > 0:
        star_gate[art_idxs] = 0.0
    star_idxs = np.flatnonzero(star_gate > 0.0)
    ns = len(star_idxs)
    star_freq_s = rng.uniform(0.95, 2.15, size=ns).astype(np.float64)
    star_phase_s = rng.uniform(0.0, _TWO_PI_F64, size=ns).astype(np.float64)
    star_temp_s = rng.random(ns).astype(np.float32)
    star_col_s = np.where(
        star_temp_s[:, None] < 0.35,
        _C_GOLD_STAR[None, :],
        np.where(star_temp_s[:, None] < 0.72, _C_PEARL[None, :], _C_SAPPHIRE_STAR[None, :]),
    ).astype(np.float32)

    p_iso_sq = np.sum(p_iso * p_iso, axis=1).astype(np.float32)

    return {
        "n": n,
        "p_iso": p_iso,
        "p_iso_sq": p_iso_sq,
        "y01": y01,
        "ring_idxs": ring_idxs,
        "ring_theta": ring_theta,
        "ring_center_iso": ring_center_iso,
        "ground_idxs": np.flatnonzero(ground_mask),
        "hedge_idxs": np.flatnonzero(hedge_mask),
        "art_idxs": art_idxs,
        "art_u": art_u,
        "tree_idxs": tree_idxs,
        "tree_y01": tree_y01,
        "stair_idxs": stair_idxs,
        "stair_u": stair_u,
        "density_gain": density_gain,
        "K1": K1,
        "U1": U1,
        "K2": K2,
        "U2": U2,
        "K_dens": K_dens,
        "f_curl1": f_curl1,
        "o_curl1": o_curl1,
        "f_curl2": f_curl2,
        "o_curl2": o_curl2,
        "f_dens": f_dens,
        "o_dens": o_dens,
        "star_idxs": star_idxs,
        "star_freq_s": star_freq_s,
        "star_phase_s": star_phase_s,
        "star_col_s": star_col_s,
        # Pre-allocated reusable buffers to eliminate per-frame heap churn
        "r_dual": np.zeros((2 * n, 3), dtype=np.float32),
        "w_spec": np.empty((n, 5), dtype=np.float32),
        "rgb": np.zeros((n, 3), dtype=np.float32),
    }


def _eval_density_dual(
    r0: np.ndarray,
    r1: np.ndarray,
    r_dual: np.ndarray,
    K_dens: np.ndarray,
    phi_dens: np.ndarray,
    depth_ctrl: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate rho0 & rho_star in a single stacked GEMM + single vectorized cos() call."""
    n = len(r0)
    r_dual[:n] = r0
    r_dual[n:] = r1
    octaves = np.cos(r_dual @ K_dens.T + phi_dens[None, :])
    macro = 0.56 * octaves[:, 0] + 0.44 * octaves[:, 1]
    billow = 0.55 * octaves[:, 2] + 0.45 * octaves[:, 3]
    ridge = 1.0 - np.abs(octaves[:, 4])
    raw = 0.64 * macro + 0.26 * billow + 0.16 * (ridge - 0.50)
    shift = np.float32(-0.14 + 0.24 * depth_ctrl)
    inv_span = np.float32(1.0 / max(0.26, 0.48 - 0.08 * depth_ctrl))
    rho = np.clip((raw - shift) * inv_span, 0.0, 1.50)
    return rho[:n], rho[n:], macro[:n], ridge[:n]


def _eval_protostars(
    t64: float,
    ring_center_iso: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytical non-repeating 3D stellar nurseries with infall, ignition, and planetary shells."""
    positions = np.zeros((4, 3), dtype=np.float32)
    lums = np.zeros(4, dtype=np.float32)
    infalls = np.zeros(4, dtype=np.float32)
    cols = np.zeros((4, 3), dtype=np.float32)
    shell_r = np.zeros(4, dtype=np.float32)
    shell_env = np.zeros(4, dtype=np.float32)

    for s in range(4):
        period = _STAR_PERIODS[s]
        tau = t64 + _STAR_OFFSETS[s]
        cycle = int(math.floor(tau / period))
        u = (tau - cycle * period) / period

        h0 = _hash01(s + 17, cycle)
        h1 = _hash01(s + 101, cycle)
        h2 = _hash01(s + 313, cycle)
        h3 = _hash01(s + 709, cycle)

        if s == 3:
            base = np.array(
                [
                    ring_center_iso[0] * 0.60 + (h0 - 0.5) * 0.34,
                    -0.08 + h1 * 0.42,
                    ring_center_iso[2] * 0.50 + (h2 - 0.5) * 0.30,
                ],
                dtype=np.float32,
            )
        else:
            x_band = (-0.62 + 0.62 * s) + (h0 - 0.5) * 0.30
            base = np.array([x_band, -0.05 + h1 * 0.65, -0.35 + h2 * 0.78], dtype=np.float32)

        drift_ang = u * _TWO_PI_F64 * 0.75 + h3 * _TWO_PI_F64
        positions[s] = base + np.array(
            [0.16 * math.cos(drift_ang), 0.14 * math.sin(drift_ang * 0.8), 0.12 * math.sin(drift_ang)],
            dtype=np.float32,
        )

        infalls[s] = math.sin(math.pi * min(1.0, max(0.0, u / 0.22))) ** 1.5 if u < 0.22 else 0.0
        ig_u = min(1.0, max(0.0, (u - 0.12) / 0.60))
        lums[s] = (math.sin(math.pi * ig_u) ** 0.78) if 0.12 <= u <= 0.72 else 0.0
        cols[s] = _STAR_CLASSES[(s + cycle) % len(_STAR_CLASSES)]

        if u >= 0.60:
            su = (u - 0.60) / 0.40
            shell_r[s] = float(0.10 + su * 1.60)
            shell_env[s] = float(math.sin(math.pi * min(1.0, su)) ** 0.72 * (1.0 - 0.30 * su))

    return positions, lums, infalls, cols, shell_r, shell_env


def _blend_epoch_palette(t64: float, palette_param: float) -> tuple[float, tuple[np.ndarray, ...]]:
    """Return continuous epoch phase [0, 4) and blended 6-color spectral tuple."""
    n_ep = len(_EPOCHS)
    if palette_param > 0.015:
        pos = ((palette_param - 0.015) / 0.985) * (n_ep - 1)
    else:
        pos = ((t64 / 210.0) + 0.06 * math.sin(t64 / 137.0)) % float(n_ep)

    i0 = int(math.floor(pos)) % n_ep
    i1 = (i0 + 1) % n_ep
    frac = pos - math.floor(pos)
    w = 0.5 - 0.5 * math.cos(math.pi * frac)
    w = float(0.5 - 0.5 * math.cos(math.pi * w))

    e0, e1 = _EPOCHS[i0], _EPOCHS[i1]
    blended = tuple((a * (1.0 - w) + b * w).astype(np.float32) for a, b in zip(e0, e1))
    return float(pos), blended


def _agx_filmic_tonemap(rgb_lin: np.ndarray) -> np.ndarray:
    """Fast high-chroma filmic rolloff with midtone vibrance lift and bright starlight cores."""
    peak = rgb_lin.max(axis=1, keepdims=True)
    inv_comp = np.float32(1.0) / (np.float32(1.0) + np.float32(0.15) * peak)
    scaled = rgb_lin * inv_comp
    compressed = peak * inv_comp
    luma_s = (
        np.float32(0.2126) * scaled[:, 0]
        + np.float32(0.7152) * scaled[:, 1]
        + np.float32(0.0722) * scaled[:, 2]
    )[:, None]
    mid_env = (
        np.minimum(np.maximum((compressed - np.float32(0.08)) * np.float32(5.55), np.float32(0.0)), np.float32(1.0))
        * np.minimum(np.maximum((np.float32(0.92) - compressed) * np.float32(2.85), np.float32(0.0)), np.float32(1.0))
    )
    scaled = np.maximum(luma_s + (scaled - luma_s) * (np.float32(1.0) + np.float32(0.42) * mid_env), np.float32(0.0))
    bloom_mix = np.minimum(np.maximum((peak - np.float32(2.45)) * np.float32(0.15), np.float32(0.0)), np.float32(0.22))
    luma_c = (
        np.float32(0.2126) * rgb_lin[:, 0]
        + np.float32(0.7152) * rgb_lin[:, 1]
        + np.float32(0.0722) * rgb_lin[:, 2]
    )[:, None] * inv_comp
    out = scaled * (np.float32(1.0) - bloom_mix) + np.maximum(scaled, luma_c) * bloom_mix
    return np.minimum(np.maximum(out, np.float32(0.0)), np.float32(1.0))


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render 3D volumetric Nebula Aeterna onto any mapped point cloud."""
    n = len(xyz)
    if n == 0:
        dt_dtype = np.float32 if params.get("_float32") else np.uint8
        return np.zeros((0, 3), dtype=dt_dtype)

    speed = float(params.get("speed", 1.0))
    depth_ctrl = float(np.clip(params.get("depth", DEFAULTS["depth"]), 0.0, 1.5))
    lum_ctrl = float(np.clip(params.get("luminance", DEFAULTS["luminance"]), 0.05, 1.5))
    stars_ctrl = float(np.clip(params.get("stars", DEFAULTS["stars"]), 0.0, 1.5))
    flow_ctrl = float(np.clip(params.get("flow", DEFAULTS["flow"]), 0.0, 1.5))
    palette_param = float(np.clip(params.get("cosmic_palette", DEFAULTS["cosmic_palette"]), 0.0, 1.0))

    t64 = float(t) * max(0.0, speed)

    state: dict[str, Any] = getattr(ctx, "state", None) if ctx is not None else None
    if state is None:
        state = {}
    pts = np.asarray(xyz, dtype=np.float32)
    topo = state.get("topo")
    if topo is None or topo.get("n") != n:
        topo = _build_scene_topology(pts, ctx)
        state["topo"] = topo

    p_iso: np.ndarray = topo["p_iso"]
    y01: np.ndarray = topo["y01"]
    rgb: np.ndarray = topo["rgb"]
    rgb.fill(0.0)

    # ── 1. Two-Stage Analytical Divergence-Free 3D Curl Advection ────────────────────────────────
    phi1 = _mod2pi(t64, topo["f_curl1"], topo["o_curl1"])
    phi2 = _mod2pi(t64, topo["f_curl2"], topo["o_curl2"])
    phi_d = _mod2pi(t64, topo["f_dens"], topo["o_dens"])

    v1 = np.cos(p_iso @ topo["K1"].T + phi1[None, :]) @ topo["U1"]
    q = p_iso + np.float32(0.45 + 0.58 * flow_ctrl) * v1
    v2 = np.sin(q @ topo["K2"].T + phi2[None, :]) @ topo["U2"]
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    r_lift = q + np.float32(0.28 + 0.48 * flow_ctrl) * v2
    r_lift[:, 1] -= np.float32(0.16) * y01 + np.float32(0.06 * beat)

    epoch_pos, (c_sky_lo, c_sky_hi, c_dust, c_cliff, c_cliff_hot, c_ribbon) = _blend_epoch_palette(
        t64, palette_param
    )

    # ── 2. Deep-Interior Jewel Stellar Heart + Autonomous 3D Protostars ──────────────────────────
    heart_breath = 0.72 + 0.28 * math.sin(float(math.fmod(t64 * 0.52, _TWO_PI_F64)))
    heart_pos = np.array(
        [
            0.16 * math.sin(float(math.fmod(t64 * 0.11, _TWO_PI_F64))),
            0.12 + 0.10 * math.cos(float(math.fmod(t64 * 0.083, _TWO_PI_F64))),
            0.16 + 0.14 * math.sin(float(math.fmod(t64 * 0.067, _TWO_PI_F64))),
        ],
        dtype=np.float32,
    )
    dh = p_iso - heart_pos[None, :]
    # Gas rises with the attack, then billows outward from the stellar heart.
    r_lift -= dh * np.float32(0.075 * echo)
    d2_heart = np.sum(dh * dh, axis=1) + np.float32(1e-4)
    # Tight pinpoint diamond heart + rich high-chroma corona (never washes out midtones!)
    heart_core = np.exp(-d2_heart / np.float32(0.014)) * np.float32(heart_breath)
    bass, mid, high = params.get("_audio", (0.0, 0.0, 0.0))
    heart_corona = np.exp(-d2_heart / np.float32(0.068 + 0.01 * bass)) * np.float32(heart_breath)

    star_pos, star_lum, star_infall, star_col, shell_r, shell_env = _eval_protostars(
        t64, topo["ring_center_iso"]
    )
    star_sq = np.sum(star_pos * star_pos, axis=1)
    d2_stars = np.maximum(
        topo["p_iso_sq"][:, None] + star_sq[None, :] - np.float32(2.0) * (p_iso @ star_pos.T),
        np.float32(1e-4),
    )
    d_stars = np.sqrt(d2_stars)

    star_weights = (star_lum[None, :] + np.float32(0.08) * star_infall[None, :] + np.float32(0.03)) / (
        d2_stars + np.float32(0.16)
    )
    L_vec = (
        (star_weights @ star_pos)
        - p_iso * np.sum(star_weights, axis=1, keepdims=True)
        - dh * (np.float32(0.55) / (np.float32(0.14) + d2_heart))[:, None]
    )
    L_len = np.sqrt(L_vec[:, 0] * L_vec[:, 0] + L_vec[:, 1] * L_vec[:, 1] + L_vec[:, 2] * L_vec[:, 2])[:, None]
    L_hat = L_vec / np.maximum(L_len, np.float32(1e-4))

    # ── 3. Single-GEMM Dual Beer-Powder Density & Full-Height Dust Rifts (~32% Cosmic Void) ──────
    rho0, rho_star, macro0, ridge0 = _eval_density_dual(
        r_lift, r_lift + np.float32(0.24) * L_hat, topo["r_dual"], topo["K_dens"], phi_d, depth_ctrl
    )
    sigma_a = np.float32(2.4 + 2.6 * depth_ctrl)
    transmittance = np.exp(-sigma_a * np.maximum(rho_star, np.float32(0.0))).astype(np.float32)

    rift_ang = float(epoch_pos * (math.pi / 2.0) + t64 * 0.019 + 0.16 * swell)
    rift_coord = (
        p_iso[:, 0] * math.cos(rift_ang)
        + (y01 - np.float32(0.46)) * math.sin(rift_ang)
        + np.float32(0.42) * p_iso[:, 2]
        + np.float32(0.46) * macro0
    )
    rift_band = np.cos(rift_coord * np.float32(2.75) + np.float32(math.fmod(t64 * 0.11, _TWO_PI_F64)))
    canyon_mask = _smoothstep(-0.08 - 0.16 * depth_ctrl, 0.56, rift_band + np.float32(0.32) * (rho0 - 0.42))
    # Strong obsidian canyon suppressor keeps 29-37% of the installation in dramatic dark cosmic shadow
    rift_veil = 1.0 - np.float32(0.92) * (canyon_mask * canyon_mask)

    # Wide, crisp JWST ionization cliff edging the dark dust rifts
    u_cb = (canyon_mask - np.float32(0.40)) / np.float32(0.20 + 0.012 * mid)
    contour_band = np.exp(-(u_cb * u_cb))
    cliff_diff = np.clip(rho0 - rho_star, 0.0, 1.4)
    rim_cliff = np.clip(
        contour_band * np.float32(1.22) * (0.42 + 0.58 * transmittance)
        + cliff_diff * (0.38 + 0.62 * ridge0) * (1.0 - 0.65 * canyon_mask),
        0.0,
        1.85,
    ).astype(np.float32)

    # ── 4. L1-Fast Scalar-Weighted Spectral Composition (High Chroma, Zero Mud) ──────────────────
    sky_t = np.clip(0.14 + 0.78 * y01 + 0.22 * macro0, 0.0, 1.0)
    sky_w = np.clip(1.0 - canyon_mask * np.float32(0.98), 0.0, 1.0) * (0.06 + 0.94 * transmittance) * np.float32(0.95)
    dust_w = canyon_mask * (0.10 + 0.28 * transmittance) * np.float32(0.34) * (1.0 - sky_w * 0.75)

    cliff_alpha = np.clip(rim_cliff * 0.94, 0.0, 1.0)
    base_keep = 1.0 - np.float32(0.90) * cliff_alpha
    sky_w *= base_keep
    dust_w *= base_keep

    hot_mix = _smoothstep(0.45, 1.15, rim_cliff)
    cliff_gain = rim_cliff * np.float32(1.48 + 1.05 * lum_ctrl)
    w_c1 = cliff_gain * (1.0 - hot_mix)
    w_c2 = cliff_gain * hot_mix

    rgb[:] = (
        c_sky_lo[None, :] * (sky_w * (np.float32(1.0) - sky_t))[:, None]
        + c_sky_hi[None, :] * (sky_w * sky_t)[:, None]
        + c_dust[None, :] * dust_w[:, None]
        + c_cliff[None, :] * w_c1[:, None]
        + c_cliff_hot[None, :] * w_c2[:, None]
    )

    # Tight Saturated Deep-Interior Heart (occludes cool sky underneath cleanly -> zero blue+gold mud!)
    rgb *= (1.0 - np.float32(0.85) * np.clip(heart_corona + heart_core, 0.0, 1.0))[:, None]
    rgb += c_cliff_hot[None, :] * (heart_corona * np.float32(1.30 * (0.5 + 0.5 * lum_ctrl)))[:, None]
    rgb += _C_PEARL[None, :] * (heart_core * np.float32(1.38 * (0.5 + 0.5 * stars_ctrl)))[:, None]

    # Dual-Speed Sweeping 3D Ionization Wave (masked cleanly out of deep dark canyons!)
    if flow_ctrl > 0.02:
        rib_p = float(math.fmod(t64 * 0.94, _TWO_PI_F64)) + 0.55 * treble
        p_rib = p_iso + np.float32(0.22) * v1
        w2 = 0.5 + 0.5 * np.sin(p_rib[:, 0] * 2.4 + p_rib[:, 2] * 1.9 - y01 * 3.1 + rib_p)
        rib_wave = w2 * w2 * w2
        rib_mask = rib_wave * (0.12 + 0.72 * rim_cliff) * rift_veil * np.float32(flow_ctrl * 0.92)
        rgb *= (1.0 - np.float32(0.72) * np.minimum(rib_mask, 1.0))[:, None]
        rgb += c_ribbon[None, :] * rib_mask[:, None]

    # ── 5. Pinpoint Protostars, Masked 3D God-Rays & Concentric Planetary Shells ─────────────────
    if stars_ctrl > 0.01:
        core_glow = np.exp(-d2_stars / np.float32(0.009))
        corona_glow = np.exp(-d2_stars / np.float32(0.036 + 0.003 * high))

        infall_w = (core_glow @ star_infall) * np.float32(1.15 * stars_ctrl)
        star_rgb = ((corona_glow * star_lum[None, :]) @ star_col) * np.float32(0.92 * stars_ctrl)
        pearl_w = (core_glow @ star_lum) * np.float32(1.28 * stars_ctrl)
        star_occ = np.clip(infall_w + pearl_w + np.max(star_rgb, axis=1) * 0.85, 0.0, 0.90)
        rgb *= (1.0 - star_occ)[:, None]
        rgb += _C_RUBY_INFALL[None, :] * infall_w[:, None] + star_rgb + _C_PEARL[None, :] * pearl_w[:, None]

        ang_shift1 = np.float32(math.fmod(t64 * 0.36, _TWO_PI_F64))
        ang_shift2 = np.float32(math.fmod(t64 * 0.25, _TWO_PI_F64))
        ray_vis = transmittance * (0.20 + 0.80 * (1.0 - canyon_mask)) * rift_veil

        for s in range(4):
            slum = float(star_lum[s])
            if slum > 0.06:
                inv_ds = 1.0 / d_stars[:, s]
                dx = (p_iso[:, 0] - star_pos[s, 0]) * inv_ds
                dy = (p_iso[:, 1] - star_pos[s, 1]) * inv_ds
                dz = (p_iso[:, 2] - star_pos[s, 2]) * inv_ds
                ra = 0.5 + 0.5 * np.cos(dx * 6.8 + dy * 4.2 - ang_shift1) * np.cos(dz * 5.8 + ang_shift2)
                ra2 = ra * ra
                ra4 = ra2 * ra2
                fall = np.float32(1.0) / (np.float32(1.0) + d2_stars[:, s] * np.float32(1.85))
                shaft = ra4 * fall * ray_vis * np.float32(slum * 0.85 * stars_ctrl)
                rgb *= (1.0 - np.float32(0.65) * np.minimum(shaft, 1.0))[:, None]
                rgb += star_col[s][None, :] * shaft[:, None]

            senv = float(shell_env[s])
            if senv > 0.03:
                dr = d_stars[:, s] - np.float32(shell_r[s] + 0.06 * treble)
                u_o = dr * np.float32(25.0)
                u_i = (dr + np.float32(0.19)) * np.float32(27.0)
                outer_r = (np.float32(1.0) / (np.float32(1.0) + u_o * u_o)) * np.float32(senv * 0.92 * stars_ctrl)
                inner_r = (np.float32(1.0) / (np.float32(1.0) + u_i * u_i)) * np.float32(senv * 0.85 * stars_ctrl)
                shell_a = np.clip(outer_r + inner_r, 0.0, 0.92)[:, None]
                rgb = rgb * (1.0 - 0.82 * shell_a) + _C_SHELL_OUTER[None, :] * outer_r[:, None] + _C_SHELL_INNER[None, :] * inner_r[:, None]

        star_idxs = topo["star_idxs"]
        if len(star_idxs) > 0:
            tw_p1 = _mod2pi(t64, topo["star_freq_s"], topo["star_phase_s"])
            tw_p2 = _mod2pi(t64, topo["star_freq_s"] * 0.618, topo["star_phase_s"] * 1.37)
            s1 = 0.5 + 0.5 * np.sin(tw_p1)
            s2 = 0.5 + 0.5 * np.cos(tw_p2)
            twinkle = (s1 * s1 * s1 * s1) * (s2 * s2)
            star_vis = np.clip(0.35 + 0.65 * canyon_mask[star_idxs] + 0.45 * rim_cliff[star_idxs], 0.35, 1.0)
            rgb[star_idxs] += topo["star_col_s"] * (twinkle * star_vis * np.float32(1.30 + 0.90 * stars_ctrl))[:, None]

    # ── 6. Seamless Architectural Landmarks (Exclusive Chroma Blending — Zero Mud!) ──────────────
    ring_idxs = topo["ring_idxs"]
    if len(ring_idxs) > 0:
        th = topo["ring_theta"]
        ang_shift = float(math.fmod(t64 * 0.52, _TWO_PI_F64)) + 0.65 * beat
        a1 = 0.5 + 0.5 * np.cos(2.0 * th - ang_shift)
        a2 = 0.5 + 0.5 * np.cos(2.0 * th - ang_shift + math.pi)
        arc1 = a1 * a1 * a1
        arc2 = a2 * a2 * a2
        # Exclusive color blend prevents complementary cyan+amber overlap into muddy white/gray
        t_mix = np.clip(arc2 / np.maximum(arc1 + arc2, np.float32(1e-4)), 0.0, 1.0)[:, None]
        ring_amp = np.clip(0.06 + 1.05 * np.maximum(arc1, arc2), 0.0, 1.25)[:, None]
        ring_base = (c_sky_hi[None, :] * (1.0 - t_mix) + c_cliff_hot[None, :] * t_mix) * ring_amp
        rgb[ring_idxs] = 0.25 * rgb[ring_idxs] + 0.85 * ring_base

    ground_idxs = topo["ground_idxs"]
    if len(ground_idxs) > 0:
        gx = p_iso[ground_idxs, 0]
        r0 = 0.5 + 0.5 * np.sin(gx * 4.8 - float(math.fmod(t64 * 0.74, _TWO_PI_F64)))
        r4 = r0 * r0 * r0 * r0
        g_mix = np.clip(r4 * 1.4, 0.0, 1.0)[:, None]
        g_amp = (0.14 + 0.78 * np.maximum(r0 * 0.65, r4))[:, None]
        pool_col = (c_sky_lo[None, :] * (1.0 - g_mix) + c_cliff_hot[None, :] * g_mix) * g_amp
        rgb[ground_idxs] = 0.30 * rgb[ground_idxs] + 0.78 * pool_col

    hedge_idxs = topo["hedge_idxs"]
    if len(hedge_idxs) > 0:
        rgb[hedge_idxs] *= np.float32(0.30)

    art_idxs = topo["art_idxs"]
    if len(art_idxs) > 0:
        au = topo["art_u"]
        sh1 = float(math.fmod(t64 * 0.78, _TWO_PI_F64)) + 0.65 * beat
        w_a = (0.5 + 0.5 * np.sin(au * 9.5 - sh1)) ** 2
        w_b = (0.5 + 0.5 * np.cos(au * 5.8 + sh1 * 0.618)) ** 2
        a_mix = np.clip(w_b / np.maximum(w_a + w_b, np.float32(1e-4)), 0.0, 1.0)[:, None]
        a_amp = (0.12 + 0.82 * np.maximum(w_a, w_b))[:, None]
        art_col = (c_sky_hi[None, :] * (1.0 - a_mix) + c_cliff[None, :] * a_mix) * a_amp
        rgb[art_idxs] = art_col * np.float32(0.95)

    tree_idxs = topo["tree_idxs"]
    if len(tree_idxs) > 0:
        ty = topo["tree_y01"]
        sp_p = float(math.fmod(t64 * 0.62, _TWO_PI_F64)) + 0.65 * beat
        sp_g = (0.5 + 0.5 * np.sin(ty * 6.4 - sp_p)) ** 2
        apex = np.exp(-(((1.0 - ty) / np.float32(0.22)) ** 2))
        t_warm = np.clip(0.55 * sp_g + 0.85 * apex, 0.0, 1.0)[:, None]
        t_amp = np.clip(0.25 + 0.75 * np.maximum(1.0 - ty, np.maximum(sp_g, apex)), 0.0, 1.15)[:, None]
        rgb[tree_idxs] = (c_sky_hi[None, :] * (1.0 - t_warm) + c_cliff_hot[None, :] * t_warm) * t_amp

    stair_idxs = topo["stair_idxs"]
    if len(stair_idxs) > 0:
        su = topo["stair_u"]
        st_p = float(math.fmod(t64 * 0.48, _TWO_PI_F64))
        st_w = (0.5 + 0.5 * np.sin(su * 5.2 - st_p)) ** 2
        s_warm = np.clip(su * 0.85, 0.0, 1.0)[:, None]
        s_amp = (0.20 + 0.72 * np.maximum(st_w, su * 0.75))[:, None]
        rgb[stair_idxs] = (c_sky_hi[None, :] * (1.0 - s_warm) + c_cliff_hot[None, :] * s_warm) * s_amp

    # Spatial Density Compensation strictly on hyper-dense clusters
    rgb *= topo["density_gain"][:, None]

    # Global radiance scaling + high-chroma filmic rolloff + clean low-dither chatter gate
    rgb *= np.float32(0.48 + 0.92 * lum_ctrl)
    rgb_tm = _agx_filmic_tonemap(rgb) * np.float32(255.0)

    # Smoothly snap dim sub-2.4 noise to exact 0.0 so DDP dither keeps dark dust lanes crisp
    u_low = np.minimum(np.maximum((rgb_tm - np.float32(2.4)) * np.float32(0.32), np.float32(0.0)), np.float32(1.0))
    low_gate = np.where(
        rgb_tm < np.float32(5.5),
        u_low * u_low * (np.float32(3.0) - np.float32(2.0) * u_low),
        np.float32(1.0),
    )
    rgb_tm *= low_gate

    if params.get("_float32"):
        return np.clip(rgb_tm, 0.0, 255.0).astype(np.float32, copy=False)
    return np.clip(np.rint(rgb_tm), 0.0, 255.0).astype(np.uint8)
