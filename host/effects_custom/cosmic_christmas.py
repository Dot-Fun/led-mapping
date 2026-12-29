"""Cosmic Christmas — Infinitely Non-Repeating 360° Volumetric Holiday Light Show.

Inspired by the entire lyrical arc of Michael Bublé's *Christmas* album and engineered
for 60 FPS real-time playback, omnidirectional 360° human legibility, and mathematically
non-repeating procedural evolution (anchored to wall-clock `show_time(t)` + incommensurate
irrational oscillators + SplitMix64 procedural comet & chapter choreography so you never
see the same sequence twice):

  Five Procedurally Evolving Michael Bublé *Christmas* Album Chapters:
    0. Festive Hearth & Candy-Cane Nebula
       ("It's Beginning to Look a Lot Like Christmas", "Holly Jolly Christmas", "Jingle Bells")
       Deep pine-emerald voids, holly-crimson ionization cliffs, champagne-gold rims,
       spiraling candy-cane ribbons, and dashing ruby-gold shooting stars.
    1. Celestial Snowfall & Glacial Starlight
       ("White Christmas", "Cold December Night", "Winter Wonderland")
       Arctic-indigo starlit canyons, frost-cyan auroral veils, candlelit-gold crests,
       and diamond-silver shooting stars trailing winter snow-glitter.
    2. Star of Bethlehem & Sacred Cathedral
       ("Silent Night", "Ave Maria", "I'll Be Home for Christmas")
       Abyssal royal-sapphire velvet void illuminated by a radiant golden-ivory Star of
       Bethlehem casting volumetric 3D God-rays in all directions, with rose-gold comets.
    3. Velvet Midnight Jazz & Electric Frost
       ("Blue Christmas", "Christmas (Baby Please Come Home)")
       Sultry Rat-Pack midnight-sapphire nebula clouds contrasted against vivid crimson-ruby
       and electric-rose jazz neon rims with twin sapphire-and-scarlet shooting stars.
    4. Golden Fireside & Champagne Finale
       ("Have Yourself a Merry Little Christmas", "Santa Baby", "All I Want for Christmas Is You",
        "Santa Claus Is Coming to Town", "Mis Deseos / Feliz Navidad")
       Deep burgundy-obsidian hearth shadows igniting into molten amber-gold, cranberry-garnet,
       and festive emerald-aurora ribbons with celebratory gold-and-emerald shooting stars.

  Key Features:
    - 100% Venue-Neutral & 360° Isotropic: purely world-space 3D fields, Fibonacci-sphere
      divergence-free curl turbulence, spherical Star of Bethlehem God-rays, and omnidirectional
      3D shooting-star trajectories scaled to the installation's actual 3D bounding ellipsoid.
    - Christmas Shooting Stars & Faceted Glitter: 6 concurrent procedural 3D holiday comets
      slicing through the volume with blazing diamond heads, jewel-toned tapered tails, and
      sparkling tinsel-glitter wakes localized strictly to lit forms.
    - 60 FPS Vectorized Hot Loop: fused GEMM wave projections, single-GEMM 6-comet solver,
      and fast power-of-two ray beams for sub-2ms render times.
    - Gentle Audio Reactivity: reads Studio's smoothed `_music` (beat, swell, air) and
      `_music_tail` follow-through with exact silent parity at zero.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

try:
    from _scene_extras import show_time as _wall_show_time
except Exception:  # pragma: no cover - fallback when imported outside effects_custom
    def _wall_show_time(t: float) -> float:
        return float(t)

NAME = "Cosmic Christmas"
DESCRIPTION = (
    "60 FPS non-repeating 360° Cosmic Christmas inspired by Michael Bublé's Christmas album: "
    "procedural holiday chapters, Star of Bethlehem 3D God-rays, Christmas shooting stars, "
    "and faceted festive glitter."
)
DEFAULTS = {
    "speed": 1.0,
    "shooting_stars": 0.90,
    "glitter": 0.85,
    "cosmic_depth": 0.80,
    "warmth": 0.72,
    "album_chapter": 0.0,
}

_TWO_PI_F64 = 2.0 * math.pi

# ── Five Michael Bublé "Christmas" Album Chapters (Unmistakable Christmas Jewel RGB) ───
# Tuple: (sky_deep, sky_bright, void_shadow, cliff_primary, cliff_hot, accent_ribbon, comet_tint)
# Unused channels in void_shadow are exact 0.0 to eliminate low-bit dither chatter.
_CHAPTERS = [
    # 0: Festive Hearth & Candy-Cane Nebula (Pine Evergreen + Holly Crimson + Champagne Gold)
    (
        np.array([0.000, 0.260, 0.060], dtype=np.float32),
        np.array([0.000, 0.960, 0.240], dtype=np.float32),
        np.array([0.000, 0.042, 0.000], dtype=np.float32),
        np.array([1.000, 0.015, 0.025], dtype=np.float32),
        np.array([1.000, 0.780, 0.080], dtype=np.float32),
        np.array([1.000, 0.020, 0.030], dtype=np.float32),
        np.array([1.000, 0.040, 0.040], dtype=np.float32),
    ),
    # 1: White Christmas & Winter Wonderland (Frosted Midnight + Holly Red Ribbons + Candle Gold)
    (
        np.array([0.000, 0.140, 0.440], dtype=np.float32),
        np.array([0.040, 0.880, 1.000], dtype=np.float32),
        np.array([0.000, 0.000, 0.050], dtype=np.float32),
        np.array([1.000, 0.020, 0.040], dtype=np.float32),
        np.array([1.000, 0.920, 0.740], dtype=np.float32),
        np.array([0.000, 0.940, 0.260], dtype=np.float32),
        np.array([1.000, 0.050, 0.060], dtype=np.float32),
    ),
    # 2: Star of Bethlehem & Silent Night (Cathedral Sapphire + Bethlehem Gold + Velvet Crimson)
    (
        np.array([0.010, 0.000, 0.380], dtype=np.float32),
        np.array([0.040, 0.500, 1.000], dtype=np.float32),
        np.array([0.000, 0.000, 0.046], dtype=np.float32),
        np.array([1.000, 0.560, 0.020], dtype=np.float32),
        np.array([1.000, 0.900, 0.240], dtype=np.float32),
        np.array([1.000, 0.020, 0.050], dtype=np.float32),
        np.array([1.000, 0.800, 0.140], dtype=np.float32),
    ),
    # 3: Santa Claus Is Coming to Town / All I Want for Christmas (Santa Ruby Red + Snow Gold + Pine Emerald)
    (
        np.array([0.340, 0.000, 0.015], dtype=np.float32),
        np.array([1.000, 0.020, 0.030], dtype=np.float32),
        np.array([0.046, 0.000, 0.000], dtype=np.float32),
        np.array([0.000, 0.940, 0.220], dtype=np.float32),
        np.array([1.000, 0.840, 0.160], dtype=np.float32),
        np.array([1.000, 0.940, 0.840], dtype=np.float32),
        np.array([0.020, 0.980, 0.300], dtype=np.float32),
    ),
    # 4: Have Yourself a Merry Little Christmas / Feliz Navidad (Evergreen + Cranberry Red + Molten Gold)
    (
        np.array([0.300, 0.000, 0.025], dtype=np.float32),
        np.array([1.000, 0.030, 0.040], dtype=np.float32),
        np.array([0.044, 0.000, 0.000], dtype=np.float32),
        np.array([1.000, 0.520, 0.015], dtype=np.float32),
        np.array([1.000, 0.860, 0.140], dtype=np.float32),
        np.array([0.000, 0.960, 0.260], dtype=np.float32),
        np.array([1.000, 0.030, 0.040], dtype=np.float32),
    ),
]

_C_STAR_HEAD = np.array([1.000, 0.965, 0.860], dtype=np.float32)
_C_CANDY_WHITE = np.array([1.000, 0.950, 0.900], dtype=np.float32)
_C_HOLLY_RED = np.array([1.000, 0.015, 0.025], dtype=np.float32)
_C_GLITTER_GOLD = np.array([1.000, 0.800, 0.120], dtype=np.float32)
_C_GLITTER_RUBY = np.array([1.000, 0.015, 0.030], dtype=np.float32)
_C_GLITTER_EMERALD = np.array([0.000, 0.980, 0.260], dtype=np.float32)
_C_GLITTER_FROST = np.array([0.850, 0.960, 1.000], dtype=np.float32)
_C_WARM_HEARTH = np.array([1.000, 0.560, 0.040], dtype=np.float32)
_C_COOL_FROST = np.array([0.060, 0.800, 1.000], dtype=np.float32)

# 6 concurrent 3D Christmas shooting stars with irrational periods (never synchronize)
_NUM_COMETS = 6
_COMET_PERIODS = (5.47, 6.83, 8.17, 6.19, 7.57, 9.29)
_COMET_OFFSETS = (0.31, 1.97, 3.83, 1.21, 5.13, 7.09)
_COMET_COLORS = np.array(
    [
        [1.000, 0.015, 0.030],  # Santa-suit holly crimson
        [1.000, 0.800, 0.100],  # Bethlehem champagne gold
        [0.000, 0.980, 0.260],  # Evergreen pine emerald
        [1.000, 0.020, 0.045],  # Candy-cane peppermint red
        [0.820, 0.960, 1.000],  # Winter wonderland frost diamond
        [1.000, 0.620, 0.040],  # Sleigh-bell warm gold
    ],
    dtype=np.float32,
)

# 8 floating 3D Christmas Ornament Baubles (procedural non-repeating holiday jewels)
_NUM_ORNAMENTS = 8
_ORN_PERIODS = (7.19, 8.87, 10.31, 6.61, 9.53, 11.17, 7.97, 12.23)
_ORN_OFFSETS = (0.7, 2.4, 4.1, 5.8, 1.5, 6.9, 3.2, 8.5)
_ORN_COLORS = np.array(
    [
        [1.000, 0.015, 0.025],  # Holly ruby ornament
        [0.000, 0.960, 0.220],  # Evergreen emerald ornament
        [1.000, 0.800, 0.080],  # Champagne gold ornament
        [1.000, 0.015, 0.030],  # Crimson bauble
        [0.880, 0.960, 1.000],  # Frosted snow-pearl ornament
        [1.000, 0.020, 0.035],  # Cranberry red ornament
        [0.000, 0.960, 0.280],  # Mistletoe emerald ornament
        [1.000, 0.720, 0.060],  # Warm golden bell ornament
    ],
    dtype=np.float32,
)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    u = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _mod2pi(t64: float, freqs64: np.ndarray, offsets64: np.ndarray) -> np.ndarray:
    """Reduce temporal phases modulo 2*pi in float64 before casting to float32."""
    return np.mod(t64 * freqs64 + offsets64, _TWO_PI_F64).astype(np.float32)


def _hash01(a: int, b: int) -> float:
    """Deterministic SplitMix64 integer hash -> [0, 1)."""
    x = ((a * 0x9E3779B97F4A7C15) ^ (b * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return float((x & 0xFFFFFFFF) / 4294967296.0)


def _fibonacci_sphere(count: int, seed_rot: float = 0.0) -> np.ndarray:
    """Isotropic unit vectors on S^2 with zero axis-aligned grid bias."""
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
    """Return (K, U) with dot(K[i], U[i]) == 0 so U * cos(K·p) is divergence-free."""
    dirs = _fibonacci_sphere(count, seed_rot=seed_rot)
    irrationals = np.array([1.0, 1.618034, 1.414214, 1.732051, 2.236068, 2.645751])
    u_frac = np.linspace(0.0, 1.0, count, dtype=np.float32)
    freqs = freq_lo + (freq_hi - freq_lo) * np.mod(u_frac * irrationals[:count], 1.0)
    K = (dirs * freqs[:, None]).astype(np.float32)
    U = np.zeros_like(dirs)
    for i, d in enumerate(dirs):
        ref = (
            np.array([0.0, 1.0, 0.0], dtype=np.float32)
            if abs(float(d[1])) < 0.85
            else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )
        t_vec = np.cross(d, ref)
        t_vec /= max(1e-6, float(np.linalg.norm(t_vec)))
        u_vec = np.cross(d, t_vec)
        u_vec /= max(1e-6, float(np.linalg.norm(u_vec)))
        ang = i * 2.399963 + seed_rot
        U[i] = (math.cos(ang) * t_vec + math.sin(ang) * u_vec) * (amp / math.sqrt(count))
    return K, U.astype(np.float32)


def _topo_cache_key(pts: np.ndarray, ctx: Any) -> tuple[bytes, tuple[Any, ...]]:
    """Collision-free cache key on ordered xyz geometry + controller membership."""
    geom_digest = hashlib.blake2b(
        np.ascontiguousarray(pts, dtype=np.float32).tobytes(),
        digest_size=8,
    ).digest()
    cids = getattr(ctx, "controller_ids", None)
    ctrl_key = tuple(cids) if cids is not None else ()
    return geom_digest, ctrl_key


def _build_scene_topology(pts: np.ndarray) -> dict[str, Any]:
    """Precompute isotropic 3D coordinates, ellipsoid envelope, wavevector banks & density damping."""
    n = len(pts)
    if n == 1:
        p_iso = np.zeros((1, 3), dtype=np.float32)
        ellip = np.array([0.65, 0.65, 0.65], dtype=np.float32)
    else:
        lo = np.percentile(pts, 2, axis=0)
        hi = np.percentile(pts, 98, axis=0)
        center = (0.5 * (lo + hi)).astype(np.float32)
        span = np.ptp(pts, axis=0)
        half_scale = max(1e-3, 0.5 * float(np.max(span)))
        p_iso = np.ascontiguousarray((pts - center[None, :]) / half_scale, dtype=np.float32)
        # Actual 3D bounding ellipsoid radii so shooting stars always slice through real LEDs
        ellip = np.maximum(0.28, np.percentile(np.abs(p_iso), 90, axis=0)).astype(np.float32)

    # Venue-neutral local density damping for over-dense sculptures/clusters
    if n >= 8:
        k_nn = min(10, n)
        tree = cKDTree(p_iso)
        dists, _ = tree.query(p_iso, k=k_nn)
        mean_d = np.mean(dists[:, 1:], axis=1).astype(np.float32)
        med_d = max(1e-4, float(np.median(mean_d)))
        pack_ratio = med_d / np.maximum(mean_d, 1e-4)
        over_dense = np.clip((pack_ratio - 1.35) / 2.2, 0.0, 1.0)
        density_damp = (1.0 - 0.44 * (over_dense * over_dense)).astype(np.float32)
    else:
        density_damp = np.ones(n, dtype=np.float32)

    p_sq = np.sum(p_iso * p_iso, axis=1, dtype=np.float32)
    r_3d = np.sqrt(p_sq + 1e-6).astype(np.float32)
    r_xz = np.sqrt(p_iso[:, 0] ** 2 + p_iso[:, 2] ** 2 + 1e-6).astype(np.float32)
    theta_xz = np.arctan2(p_iso[:, 2], p_iso[:, 0]).astype(np.float32)

    # Single-stage divergence-free 3D curl basis (6 isotropic Fibonacci modes)
    K1, U1 = _make_curl_basis(6, freq_lo=1.25, freq_hi=2.85, amp=0.56, seed_rot=0.41)
    # Irrational incommensurate temporal frequencies -> mathematically never repeats
    w1_f = np.array([0.0713, -0.0587, 0.0839, -0.0671, 0.0529, -0.0911], dtype=np.float64)
    w1_o = np.array([0.3, 1.8, 3.4, 4.9, 0.9, 2.7], dtype=np.float64)

    # Fused scalar density (6) + full-height dark rift (4) wavevector bank -> 1 GEMM!
    d_dirs = _fibonacci_sphere(6, seed_rot=2.71)
    d_freqs = np.array([1.60, 2.15, 2.75, 3.35, 3.95, 4.65], dtype=np.float32)
    D_K = (d_dirs * d_freqs[:, None]).astype(np.float32)
    D_W = np.array([0.32, 0.24, 0.18, 0.12, 0.08, 0.06], dtype=np.float32)
    D_W /= float(D_W.sum())
    d_f = np.array([0.0971, -0.1193, 0.1459, -0.1711, 0.1973, -0.2267], dtype=np.float64)
    d_o = np.array([0.5, 2.4, 4.1, 1.2, 3.7, 5.1], dtype=np.float64)

    rift_dirs = _fibonacci_sphere(4, seed_rot=1.13)
    rift_freqs = np.array([1.80, 2.35, 2.05, 2.75], dtype=np.float32)
    RIFT_K = (rift_dirs * rift_freqs[:, None]).astype(np.float32)
    RIFT_W = np.array([0.42, 0.28, 0.18, 0.12], dtype=np.float32)
    rift_f = np.array([0.0641, -0.0811, 0.0523, -0.0929], dtype=np.float64)
    rift_o = np.array([1.1, 3.6, 5.2, 2.0], dtype=np.float64)

    # Fused (10, 3) matrix for single BLAS sgemm on p_adv
    DR_K_T = np.ascontiguousarray(np.vstack([D_K, RIFT_K]).T, dtype=np.float32)
    dr_f = np.concatenate([d_f, rift_f])
    dr_o = np.concatenate([d_o, rift_o])

    # 3D Star of Bethlehem isotropic God-ray axes (8 Fibonacci directions)
    RAY_AXES = _fibonacci_sphere(8, seed_rot=0.77)

    # World-space hashed faceted Christmas glitter (~30% of LEDs, zero controller seams)
    q = np.round(p_iso * 64.0).astype(np.int64)
    h = (
        (q[:, 0] * np.int64(73856093))
        ^ (q[:, 1] * np.int64(19349663))
        ^ (q[:, 2] * np.int64(83492791))
    ) & np.int64(0xFFFFFFFF)
    h = ((h ^ (h >> np.int64(16))) * np.int64(0x45D9F3B)) & np.int64(0xFFFFFFFF)
    glitter_seed = (h.astype(np.float64) / 4294967296.0).astype(np.float32)
    h2 = ((h ^ (h >> np.int64(13))) * np.int64(0x27D4EB2D)) & np.int64(0xFFFFFFFF)
    glitter_seed2 = (h2.astype(np.float64) / 4294967296.0).astype(np.float32)

    glitter_idxs = np.flatnonzero(glitter_seed < 0.30).astype(np.int32)
    glitter_freq = (0.92 + 1.48 * glitter_seed2[glitter_idxs]).astype(np.float64)
    glitter_phase = (glitter_seed[glitter_idxs] * _TWO_PI_F64 * 7.13).astype(np.float64)

    g_pal = np.empty((len(glitter_idxs), 3), dtype=np.float32)
    s2 = glitter_seed2[glitter_idxs]
    g_pal[:] = _C_GLITTER_RUBY
    g_pal[s2 >= 0.34] = _C_GLITTER_GOLD
    g_pal[s2 >= 0.64] = _C_GLITTER_EMERALD
    g_pal[s2 >= 0.86] = _C_GLITTER_FROST

    return {
        "p_iso": p_iso,
        "p_sq": p_sq,
        "ellip": ellip,
        "r_3d": r_3d,
        "r_xz": r_xz,
        "theta_xz": theta_xz,
        "density_damp": density_damp,
        "K1_T": np.ascontiguousarray(K1.T, dtype=np.float32),
        "U1": np.ascontiguousarray(U1, dtype=np.float32),
        "w1_f": w1_f,
        "w1_o": w1_o,
        "DR_K_T": DR_K_T,
        "D_W": D_W,
        "RIFT_W": RIFT_W,
        "dr_f": dr_f,
        "dr_o": dr_o,
        "RAY_AXES": RAY_AXES,
        "glitter_idxs": glitter_idxs,
        "glitter_freq": glitter_freq,
        "glitter_phase": glitter_phase,
        "glitter_pal": g_pal,
    }


def _eval_chapter_palette(t64: float, chapter_param: float) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Procedurally sequence the 5 Michael Bublé Christmas chapters without ever repeating."""
    n_ch = len(_CHAPTERS)
    if chapter_param > 0.01:
        pos = min(float(n_ch - 1), max(0.0, (chapter_param - 0.01) / 0.99 * (n_ch - 1)))
        i0 = int(math.floor(pos))
        i1 = min(n_ch - 1, i0 + 1)
        f = float(_smoothstep(0.0, 1.0, pos - i0))
    else:
        # Procedural non-repeating chapter walk: each ~27.3s segment hashes to a new
        # chapter guaranteed different from the previous one, so the album order never repeats!
        seg_len = 27.31
        seg_idx = int(math.floor(t64 / seg_len))
        frac = (t64 - seg_idx * seg_len) / seg_len

        def _chapter_for_seg(k: int) -> int:
            # Deterministic non-repeating jump using SplitMix64
            base = int(_hash01(k, 9187) * n_ch) % n_ch
            if k == 0:
                return base
            prev = int(_hash01(k - 1, 9187) * n_ch) % n_ch
            if base == prev:
                base = (base + 1 + int(_hash01(k, 3571) * (n_ch - 1))) % n_ch
            return base

        i0 = _chapter_for_seg(seg_idx)
        i1 = _chapter_for_seg(seg_idx + 1)
        # Hold each chapter's distinct identity cleanly, then crossfade smoothly over last 30%
        f = float(_smoothstep(0.70, 1.0, frac))

    ch0 = _CHAPTERS[i0]
    ch1 = _CHAPTERS[i1]
    blended = tuple(((1.0 - f) * c0 + f * c1).astype(np.float32) for c0, c1 in zip(ch0, ch1))

    weights = np.zeros(n_ch, dtype=np.float32)
    weights[i0] += 1.0 - f
    weights[i1] += f
    return blended, weights


def _eval_shooting_stars_fast(
    p_iso: np.ndarray,
    p_sq: np.ndarray,
    ellip: np.ndarray,
    t64: float,
    star_strength: float,
    comet_chapter_tint: np.ndarray,
    beat: float,
    beat_tail: float,
    air: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-GEMM vectorized 6-comet solver for 60 FPS Christmas shooting stars."""
    n = len(p_iso)
    if star_strength <= 0.01:
        z3 = np.zeros((n, 3), dtype=np.float32)
        z1 = np.zeros(n, dtype=np.float32)
        return z3, z1, z1

    heads = np.empty((_NUM_COMETS, 3), dtype=np.float32)
    tangs = np.empty((_NUM_COMETS, 3), dtype=np.float32)
    envs = np.empty(_NUM_COMETS, dtype=np.float32)
    tail_cols = np.empty((_NUM_COMETS, 3), dtype=np.float32)
    active = 0

    ex, ey, ez = float(ellip[0]), float(ellip[1]), float(ellip[2])

    for ci in range(_NUM_COMETS):
        period = _COMET_PERIODS[ci]
        shifted = t64 + _COMET_OFFSETS[ci]
        cycle_idx = int(math.floor(shifted / period))
        u = (shifted - cycle_idx * period) / period

        env = float(_smoothstep(0.03, 0.14, u) * (1.0 - _smoothstep(0.78, 0.94, u)))
        if env <= 1e-4:
            continue

        # Procedural 3D curved arc inside the installation's actual 3D bounding ellipsoid
        az = _hash01(ci * 37 + 11, cycle_idx) * _TWO_PI_F64
        elev = (_hash01(ci * 53 + 29, cycle_idx) - 0.5) * 1.45
        roll = _hash01(ci * 71 + 43, cycle_idx) * _TWO_PI_F64
        r_scale = 0.52 + 0.52 * _hash01(ci * 89 + 7, cycle_idx)
        y_off = (_hash01(ci * 101 + 19, cycle_idx) - 0.45) * 0.48 * ey

        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(elev), math.sin(elev)
        nx, ny, nz = ca * ce, se, sa * ce
        # Pure-scalar orthonormal basis (zero numpy overhead!)
        if abs(ny) < 0.85:
            bx, by, bz = -nz, 0.0, nx
        else:
            bx, by, bz = 0.0, nz, -ny
        bn = math.hypot(bx, by, bz)
        bx /= bn
        by /= bn
        bz /= bn
        # b2 = n x b1
        cx = ny * bz - nz * by
        cy = nz * bx - nx * bz
        cz = nx * by - ny * bx
        cr, sr = math.cos(roll), math.sin(roll)
        e1x, e1y, e1z = cr * bx + sr * cx, cr * by + sr * cy, cr * bz + sr * cz
        e2x, e2y, e2z = -sr * bx + cr * cx, -sr * by + cr * cy, -sr * bz + cr * cz

        ang = -1.25 + u * 2.50
        c_a, s_a = math.cos(ang), math.sin(ang)

        hx = r_scale * (c_a * e1x + s_a * e2x) * ex
        hy = r_scale * (c_a * e1y + s_a * e2y) * ey + y_off
        hz = r_scale * (c_a * e1z + s_a * e2z) * ez

        tx = (-s_a * e1x + c_a * e2x) * ex
        ty = (-s_a * e1y + c_a * e2y) * ey
        tz = (-s_a * e1z + c_a * e2z) * ez
        tn = max(1e-6, math.hypot(tx, ty, tz))

        heads[active, 0] = hx
        heads[active, 1] = hy
        heads[active, 2] = hz
        tangs[active, 0] = tx / tn
        tangs[active, 1] = ty / tn
        tangs[active, 2] = tz / tn
        envs[active] = env
        tail_cols[active] = 0.66 * _COMET_COLORS[ci] + 0.34 * comet_chapter_tint
        active += 1

    if active == 0:
        z3 = np.zeros((n, 3), dtype=np.float32)
        z1 = np.zeros(n, dtype=np.float32)
        return z3, z1, z1

    H = heads[:active]       # (M, 3)
    T = tangs[:active]       # (M, 3)
    E = envs[:active]        # (M,)
    TC = tail_cols[:active]  # (M, 3)

    # Single-GEMM squared distance & axial projection for ALL comets simultaneously!
    h_sq = np.sum(H * H, axis=1, dtype=np.float32)         # (M,)
    h_dot_t = np.sum(H * T, axis=1, dtype=np.float32)      # (M,)
    rel_sq = np.maximum(0.0, p_sq[:, None] + h_sq[None, :] - 2.0 * (p_iso @ H.T))  # (N, M)
    s_behind = h_dot_t[None, :] - (p_iso @ T.T)            # (N, M)
    perp_sq = np.maximum(0.0, rel_sq - s_behind * s_behind)
    # Round front cap: ahead of the head the tail and wake fade with distance, with no hard edge.
    ahead = np.minimum(0.0, s_behind)
    cap_sq = perp_sq + ahead * ahead

    tail_len = np.float32(0.72 + 0.34 * star_strength + 0.22 * beat_tail)
    head_r = 0.112 + 0.025 * beat
    inv_head_r2 = np.float32(1.0 / (head_r * head_r))
    tail_r = 0.092 + 0.018 * beat_tail
    inv_tail_r2 = np.float32(1.0 / (tail_r * tail_r))
    inv_wake_r2 = np.float32(1.0 / (0.19 * 0.19))

    # Crisp blazing diamond star head (max across comets prevents overlapping whiteout)
    head_w = np.exp(-rel_sq * inv_head_r2) * (E[None, :] * np.float32((1.10 + 0.25 * beat) * star_strength))

    # Crisp tapered jewel plasma tail
    frac = np.clip(s_behind / tail_len, 0.0, 1.0)
    taper = (1.0 - frac) * (1.0 - frac)
    rad_inv = inv_tail_r2 / ((1.0 + 0.42 * frac) * (1.0 + 0.42 * frac))
    tail_w = np.exp(-cap_sq * rad_inv) * taper * (E[None, :] * np.float32((0.92 + 0.20 * air) * star_strength))

    # Stardust wake for trailing Christmas glitter
    wake_len = tail_len * np.float32(1.45)
    w_taper = np.clip(1.0 - s_behind / wake_len, 0.0, 1.0)
    wake_mask = np.max(np.exp(-cap_sq * inv_wake_r2) * w_taper * E[None, :], axis=1).astype(np.float32)

    # Combine all active comets cleanly without whiteout stacking
    head_max = np.minimum(np.float32(1.0), np.max(head_w, axis=1))
    tail_max = np.minimum(np.float32(1.0), np.max(tail_w, axis=1))
    tail_sum = np.maximum(np.float32(1e-4), np.sum(tail_w, axis=1))
    # Weighted average jewel hue scaled by peak tail intensity (pure chroma, zero white blowout!)
    tail_rgb = (tail_w @ TC) * (tail_max / tail_sum)[:, None]
    comet_rgb = tail_rgb * (1.0 - head_max)[:, None] + head_max[:, None] * _C_STAR_HEAD[None, :]
    comet_alpha = np.clip(np.maximum(head_max, 0.88 * tail_max), 0.0, 0.96).astype(np.float32)
    return comet_rgb, comet_alpha, wake_mask


def render(
    xyz: np.ndarray,
    t: float,
    params: dict[str, Any],
    ctx: Any = None,
) -> np.ndarray:
    """Render Cosmic Christmas at timestamp t for arbitrary 3D mapped LED coordinates."""
    pts = np.asarray(xyz, dtype=np.float32)
    n = len(pts)
    want_f32 = bool(params.get("_float32", False))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if want_f32 else np.uint8)

    # Fetch or build collision-free topology cache in ctx.state
    cache_key = _topo_cache_key(pts, ctx)
    state = getattr(ctx, "state", None)
    topo = None
    if isinstance(state, dict):
        cached = state.get("cosmic_christmas_topo")
        if cached is not None and cached[0] == cache_key:
            topo = cached[1]
    if topo is None:
        topo = _build_scene_topology(pts)
        if isinstance(state, dict):
            state["cosmic_christmas_topo"] = (cache_key, topo)

    # Normalized UI sliders
    star_strength = float(np.clip(params.get("shooting_stars", DEFAULTS["shooting_stars"]), 0.0, 1.0))
    glitter_amt = float(np.clip(params.get("glitter", DEFAULTS["glitter"]), 0.0, 1.0))
    cosmic_depth = float(np.clip(params.get("cosmic_depth", DEFAULTS["cosmic_depth"]), 0.0, 1.0))
    warmth = float(np.clip(params.get("warmth", DEFAULTS["warmth"]), 0.0, 1.0))
    chapter_param = float(np.clip(params.get("album_chapter", DEFAULTS["album_chapter"]), 0.0, 1.0))

    # Gentle audio-reactive motion signals (exact silent parity when absent or zero)
    music = params.get("_music")
    if music is not None and len(music) >= 3:
        beat = float(np.clip(music[0], 0.0, 1.5))
        swell = float(np.clip(music[1], 0.0, 1.5))
        air = float(np.clip(music[2], 0.0, 1.5))
    else:
        beat = swell = air = 0.0

    music_tail = params.get("_music_tail")
    if music_tail is not None and len(music_tail) >= 3:
        beat_tail = float(np.clip(music_tail[0], 0.0, 1.5))
        swell_tail = float(np.clip(music_tail[1], 0.0, 1.5))
        air_tail = float(np.clip(music_tail[2], 0.0, 1.5))
    else:
        beat_tail = swell_tail = air_tail = 0.0

    # Wall-clock-anchored float64 time -> never repeats across restarts or months of uptime
    t64 = _wall_show_time(float(t))
    p_iso: np.ndarray = topo["p_iso"]
    p_sq: np.ndarray = topo["p_sq"]
    r_3d: np.ndarray = topo["r_3d"]
    r_xz: np.ndarray = topo["r_xz"]
    theta_xz: np.ndarray = topo["theta_xz"]
    density_damp: np.ndarray = topo["density_damp"]

    # Active procedural Michael Bublé Christmas album chapter palette + weights
    (
        c_sky_deep,
        c_sky_bright,
        c_void,
        c_cliff,
        c_hot,
        c_ribbon,
        c_comet_tint,
    ), ch_w = _eval_chapter_palette(t64, chapter_param)

    warm_bias = float(np.clip((warmth - 0.5) * 0.42, -0.22, 0.22))
    if warm_bias > 0.0:
        c_hot = ((1.0 - warm_bias) * c_hot + warm_bias * _C_WARM_HEARTH).astype(np.float32)
    elif warm_bias < 0.0:
        cool = -warm_bias
        c_hot = ((1.0 - cool) * c_hot + cool * _C_COOL_FROST).astype(np.float32)

    # ── 1. Divergence-Free 3D Curl-Advected Cosmic Nebula (Fused GEMMs) ───────────────
    swell_bend = np.float32(0.32 * swell + 0.16 * swell_tail)

    ph1 = _mod2pi(t64, topo["w1_f"], topo["w1_o"])
    p_adv = p_iso + np.cos(p_iso @ topo["K1_T"] + ph1[None, :] + swell_bend) @ topo["U1"]

    dr_ph = _mod2pi(t64, topo["dr_f"], topo["dr_o"])
    dr_waves = np.sin(p_adv @ topo["DR_K_T"] + dr_ph[None, :])  # (N, 10)
    dens = np.clip(0.5 + 0.74 * (dr_waves[:, :6] @ topo["D_W"]), 0.0, 1.0)
    rift_field = dr_waves[:, 6:] @ topo["RIFT_W"]

    # ── 2. Sculptural 360° Chiaroscuro & Procedural Chapter Morphology ────────────────
    rot_slow = float((t64 * 0.2131) % _TWO_PI_F64)
    rot_med = float((t64 * 0.3571) % _TWO_PI_F64)
    # Scale before wrapping: a wrapped angle times a non-integer jumps at every wrap.
    rot_shell = float((t64 * 0.2131 * 1.4) % _TWO_PI_F64)
    rot_rays = float((t64 * 0.2131 * 0.77) % _TWO_PI_F64)
    rot_candy = float((t64 * 0.3571 * 1.3) % _TWO_PI_F64)

    morph_0 = np.sin(2.0 * theta_xz + 4.4 * p_iso[:, 1] - rot_med)
    morph_1 = np.sin(3.4 * p_iso[:, 0] + 2.2 * p_iso[:, 2] + 3.8 * p_iso[:, 1] + rot_med)
    morph_2 = np.cos(4.6 * r_3d - rot_shell)
    morph_3 = np.sin(3.0 * theta_xz - 1.8 * r_xz + rot_slow)
    morph_4 = np.sin(2.0 * theta_xz - 4.0 * p_iso[:, 1] + 2.6 * r_xz - rot_med)

    chapter_morph = (
        ch_w[0] * morph_0
        + ch_w[1] * morph_1
        + ch_w[2] * morph_2
        + ch_w[3] * morph_3
        + ch_w[4] * morph_4
    )

    sculpt = 0.56 * rift_field + 0.44 * chapter_morph
    # Deeper dark-rift carving -> clean sculptural starlit negative space from every angle
    rift_cut = float(0.02 + 0.34 * cosmic_depth)
    void_mask = _smoothstep(rift_cut + 0.03, rift_cut + 0.37, sculpt)
    body_mask = 1.0 - void_mask

    # Blazing ionization cliff crests right along the dark canyon edge
    cliff_edge = np.exp(-((sculpt - (rift_cut + 0.05)) * 5.2) ** 2)
    sweep_ph = float((t64 * 0.619) % _TWO_PI_F64)
    sweep_wave = 0.5 + 0.5 * np.sin(
        2.3 * math.cos(rot_slow) * p_iso[:, 0]
        + 2.3 * math.sin(rot_slow) * p_iso[:, 2]
        + 1.6 * p_iso[:, 1]
        - sweep_ph
    )
    cliff_rim = np.clip(cliff_edge * (0.74 + 0.46 * sweep_wave + 0.18 * swell), 0.0, 1.0)

    # Pure festive holiday ribbon (with candy-cane peppermint red & white stripes!)
    ribbon_band = np.exp(-((chapter_morph - 0.48) * 4.2) ** 2)
    ribbon_alpha = np.clip(ribbon_band * body_mask * (0.56 + 0.28 * dens), 0.0, 0.90)
    # Candy-cane alternating red & snow-white peppermint barber-pole stripe along the ribbon
    candy_stripe = _smoothstep(-0.15, 0.25, np.sin(5.2 * theta_xz + 7.5 * p_iso[:, 1] - rot_candy))
    candy_weight = float(0.65 * ch_w[0] + 0.45 * ch_w[3] + 0.25 * ch_w[1])
    candy_col = (1.0 - candy_stripe)[:, None] * _C_HOLLY_RED[None, :] + candy_stripe[:, None] * _C_CANDY_WHITE[None, :]
    ribbon_col = (1.0 - candy_weight) * c_ribbon[None, :] + candy_weight * candy_col

    # Compose nebula base via strict occlusion (zero complementary mud!)
    nebula_body = (1.0 - dens)[:, None] * c_sky_deep[None, :] + dens[:, None] * c_sky_bright[None, :]
    nebula_col = nebula_body * (1.0 - ribbon_alpha[:, None]) + ribbon_col * ribbon_alpha[:, None]

    nebula_luma = (0.12 + 0.52 * dens) * body_mask
    rgb = c_void[None, :] * void_mask[:, None] + nebula_col * nebula_luma[:, None]

    # Sharp occlusion for ionization cliff crests -> pure jewel highlights, zero gray midtones
    cliff_alpha = _smoothstep(0.14, 0.72, cliff_rim) * np.float32(0.95)
    hot_t = _smoothstep(0.38, 0.86, cliff_rim * (0.72 + 0.28 * dens))
    cliff_col = (1.0 - hot_t)[:, None] * c_cliff[None, :] + hot_t[:, None] * c_hot[None, :]
    rgb = rgb * (1.0 - cliff_alpha[:, None]) + cliff_col * cliff_alpha[:, None]

    # ── 3. Star of Bethlehem & 360° Volumetric God-Rays ───────────────────────────────
    star_ph_a = float((t64 * 0.1913) % _TWO_PI_F64)
    star_ph_b = float((t64 * 0.1277) % _TWO_PI_F64)
    star_ph_c = float((t64 * 0.0839) % _TWO_PI_F64)
    ellip = topo["ellip"]
    star_pos = np.array(
        [
            0.34 * float(ellip[0]) * math.sin(star_ph_a),
            (0.24 + 0.16 * math.cos(star_ph_b)) * float(ellip[1]),
            0.34 * float(ellip[2]) * math.cos(star_ph_c + 0.7),
        ],
        dtype=np.float32,
    )
    d_star_vec = p_iso - star_pos[None, :]
    d_star_sq = np.sum(d_star_vec * d_star_vec, axis=1)
    d_star = np.sqrt(d_star_sq + 1e-6)
    star_dir = d_star_vec / d_star[:, None]

    core_r = 0.165 + 0.04 * beat + 0.025 * beat_tail
    star_core = np.exp(-d_star_sq * np.float32(1.0 / (core_r * core_r)))

    # Fast power-of-two isotropic 3D God-rays (a^14 via 4 multiplies, ~20x faster than np.power)
    ray_c = math.cos(rot_rays)
    ray_s = math.sin(rot_rays)
    rays = topo["RAY_AXES"]
    rays_rot = np.empty_like(rays)
    rays_rot[:, 0] = rays[:, 0] * ray_c - rays[:, 2] * ray_s
    rays_rot[:, 1] = rays[:, 1]
    rays_rot[:, 2] = rays[:, 0] * ray_s + rays[:, 2] * ray_c
    align = np.abs(star_dir @ rays_rot.T)
    a2 = align * align
    a4 = a2 * a2
    a8 = a4 * a4
    ray_beam = np.max(a8 * a4 * a2, axis=1)
    ray_falloff = np.exp(-d_star * np.float32(1.25))
    star_boost = float(0.75 + 0.45 * ch_w[2] + 0.22 * ch_w[4])
    god_rays = np.clip(ray_beam * ray_falloff * np.float32((0.55 + 0.24 * beat_tail) * star_boost), 0.0, 0.88)

    star_alpha = np.clip(star_core * np.float32(0.92 * star_boost) + god_rays * np.float32(0.62), 0.0, 0.95)
    star_col = star_core[:, None] * _C_STAR_HEAD[None, :] + (1.0 - star_core)[:, None] * c_hot[None, :]
    rgb = rgb * (1.0 - star_alpha[:, None]) + star_col * star_alpha[:, None]

    # ── 4. Floating 3D Christmas Ornament Baubles (Single-GEMM Procedural Jewels) ────
    orn_pos = np.empty((_NUM_ORNAMENTS, 3), dtype=np.float32)
    orn_env = np.empty(_NUM_ORNAMENTS, dtype=np.float32)
    ex, ey, ez = float(ellip[0]), float(ellip[1]), float(ellip[2])
    for oi in range(_NUM_ORNAMENTS):
        op = _ORN_PERIODS[oi]
        sh = t64 + _ORN_OFFSETS[oi]
        cyc = int(math.floor(sh / op))
        ou = (sh - cyc * op) / op
        orn_env[oi] = float(_smoothstep(0.05, 0.30, ou) * (1.0 - _smoothstep(0.68, 0.95, ou)))
        orn_pos[oi, 0] = (_hash01(oi * 41 + 3, cyc) * 1.7 - 0.85) * ex
        orn_pos[oi, 1] = (_hash01(oi * 67 + 9, cyc) * 1.5 - 0.70) * ey
        orn_pos[oi, 2] = (_hash01(oi * 97 + 17, cyc) * 1.7 - 0.85) * ez
    o_sq = np.sum(orn_pos * orn_pos, axis=1, dtype=np.float32)
    o_d2 = np.maximum(0.0, p_sq[:, None] + o_sq[None, :] - 2.0 * (p_iso @ orn_pos.T))
    orn_r = 0.145 + 0.025 * beat
    orn_w = np.exp(-o_d2 * np.float32(1.0 / (orn_r * orn_r))) * (orn_env[None, :] * np.float32(0.85))
    orn_max = np.minimum(np.float32(0.92), np.max(orn_w, axis=1))
    orn_sum = np.maximum(np.float32(1e-4), np.sum(orn_w, axis=1))
    orn_rgb = (orn_w @ _ORN_COLORS) * (orn_max / orn_sum)[:, None]
    rgb = rgb * (1.0 - orn_max[:, None]) + orn_rgb

    # ── 5. Christmas Shooting Stars (6 Omnidirectional 3D Comets) ─────────────────────
    comet_rgb, comet_alpha, wake_mask = _eval_shooting_stars_fast(
        p_iso=p_iso,
        p_sq=p_sq,
        ellip=ellip,
        t64=t64,
        star_strength=star_strength,
        comet_chapter_tint=c_comet_tint,
        beat=beat,
        beat_tail=beat_tail,
        air=air,
    )
    if star_strength > 0.01:
        c_occ = np.clip(comet_alpha * np.float32(0.94), 0.0, 0.96)
        rgb = rgb * (1.0 - c_occ[:, None]) + comet_rgb

    # ── 6. Faceted Christmas Glitter (Rim-, Ornament- & Wake-Localized Scintillation) ─
    g_idxs: np.ndarray = topo["glitter_idxs"]
    if glitter_amt > 0.01 and len(g_idxs) > 0:
        g_ph = _mod2pi(t64, topo["glitter_freq"], topo["glitter_phase"])
        s = 0.5 + 0.5 * np.sin(g_ph)
        s2 = s * s
        s4 = s2 * s2
        twinkle = s4 * s2  # s^6 via 3 multiplies (crisp faceted glints, silky 60 FPS slew)

        lit_anchor = np.maximum(
            np.maximum(cliff_rim[g_idxs] * np.float32(0.92), orn_max[g_idxs] * np.float32(1.05)),
            np.maximum(wake_mask[g_idxs] * np.float32(1.25), star_alpha[g_idxs] * np.float32(0.95)),
        )
        g_mask = _smoothstep(0.14, 0.58, lit_anchor)
        g_boost = np.float32(glitter_amt * (0.95 + 0.42 * air + 0.20 * air_tail))
        g_alpha = np.clip(twinkle * g_mask * g_boost, 0.0, 0.95)

        g_spec = _smoothstep(0.42, 0.92, twinkle)
        g_col = (1.0 - 0.50 * g_spec)[:, None] * topo["glitter_pal"] + (0.50 * g_spec)[:, None] * _C_STAR_HEAD[None, :]
        rgb[g_idxs] = rgb[g_idxs] * (1.0 - g_alpha[:, None]) + g_col * g_alpha[:, None]

    # ── 6. Density Safety, Jewel Vibrance & Anti-Chatter Dark Floor ───────────────────
    rgb *= density_damp[:, None]

    luma = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    vib = np.float32(0.28) * (1.0 - _smoothstep(0.58, 0.96, luma))
    rgb = np.maximum(0.0, rgb + (rgb - luma[:, None]) * vib[:, None])

    peak = np.max(rgb, axis=1)
    floor_gate = _smoothstep(0.032, 0.095, peak)
    rgb *= floor_gate[:, None]

    rgb = np.clip(rgb / (1.0 + 0.12 * rgb) * 1.12, 0.0, 1.0) * np.float32(255.0)

    if want_f32:
        return rgb.astype(np.float32)
    return np.rint(rgb).astype(np.uint8)
