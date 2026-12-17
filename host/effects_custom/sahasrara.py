"""Sahasrara: the crown chakra, the thousand-petal lotus.

The venue is one body of light. The floor is the root and the tops of the strands are the
crown. One cycle is two malas of seconds: 216 s, twenty breaths of 10.8 s.

* Stillness (1 breath): violet night and the bindu, a point of warm white at the crown.
* Ascent (2 breaths): one quiet light climbs the strands to the crown, centre first.
* Crown (12 breaths): the lotus opens at the crown and pours down through the venue as
  petal shells, one per breath. Each strand shows two or three shells: a dark gap, a deep
  magenta or violet body and a pink-white rim. The gap and the petal divide each shell in
  the golden ratio and the shells are the strand height over phi squared apart. Shell
  ``n`` is the integer ``n`` and prime shells carry an amber gold rim. A thousand LEDs
  glint as dew.
* Union (3 breaths): the Sri Yantra as the Meru. A Shiva pyramid rises in rose, a Shakti
  pyramid descends in violet, and the space they share turns gold, from a point to the
  whole venue. Four contour lines ride inside Shiva and five inside Shakti. The Hardy Z
  function decides which of the two leads.
* One (1 breath): every LED holds one hue, which turns from gold through pink to magenta.
* Return (1 breath): the light withdraws into the bindu.

Zeta: a walker climbs the critical line Re(s) = 1/2 at one zero per 17.5 s on average, and
the bindu flares at every zero. Primes: a chord of cos(t ln p) voices steers palette, sway
and rotation. The logarithms of the primes are rationally independent, so it never repeats.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.spatial import cKDTree

NAME = "Sahasrara · Crown Lotus"
DESCRIPTION = (
    "The crown chakra. A quiet light climbs to the crown, the thousand-petal lotus opens there "
    "and pours down in great petal shells (prime shells rimmed in gold), Shiva and Shakti "
    "interlock as the Sri Yantra and turn to gold, and the whole venue becomes one light."
)
DEFAULTS = {
    "speed": 1.0,
    "bloom": 0.85,
    "glow": 0.6,
    "yantra": 0.85,
    "dew": 0.6,
    "palette": 0.0,
}

TAU = 2.0 * math.pi
PHI = (1.0 + math.sqrt(5.0)) / 2.0
BREATH_S = 10.8  # 5.55 breaths per minute
CYCLE_BREATHS = 20.0
CYCLE_S = CYCLE_BREATHS * BREATH_S  # 216 s
ZERO_S = BREATH_S * PHI  # mean time between zeta zeros
PALETTE_S = CYCLE_S * PHI * PHI
# Accents are only ever shown at full drive: at part drive pearl turns grey and gold turns ochre.
PEARL = np.array([1.0, 0.72, 0.42], dtype=np.float32)  # warm white
GOLD = np.array([1.0, 0.47, 0.04], dtype=np.float32)  # deep amber
BLUSH = np.array([1.0, 0.55, 0.62], dtype=np.float32)  # near-white rose: crests and Shiva's edge
LILAC = np.array([0.72, 0.52, 1.0], dtype=np.float32)  # near-white lavender: Shakti's edge
ROSE = np.array([1.0, 0.12, 0.38], dtype=np.float32)  # petal rim

# Curated linear-light colour loop. Stops 0.5 apart are complements.
_STOPS = [
    (0.000, (1.00, 0.00, 0.16)),  # ruby rose
    (0.070, (1.00, 0.04, 0.03)),  # scarlet
    (0.140, (1.00, 0.16, 0.00)),  # vermilion
    (0.215, (1.00, 0.36, 0.00)),  # amber
    (0.285, (1.00, 0.60, 0.02)),  # gold
    (0.325, (0.62, 0.85, 0.02)),  # citron, kept narrow
    (0.375, (0.05, 0.90, 0.12)),  # leaf
    (0.450, (0.00, 0.85, 0.40)),  # jade
    (0.525, (0.00, 0.70, 0.75)),  # turquoise
    (0.600, (0.00, 0.35, 1.00)),  # azure
    (0.675, (0.03, 0.08, 1.00)),  # sapphire
    (0.750, (0.28, 0.00, 1.00)),  # indigo violet
    (0.825, (0.58, 0.00, 1.00)),  # amethyst
    (0.900, (1.00, 0.00, 0.80)),  # magenta
    (0.955, (1.00, 0.00, 0.42)),  # hot pink
    (1.000, (1.00, 0.00, 0.16)),
]
_LUT_N = 1024
_xs = np.array([s[0] for s in _STOPS])
_cs = np.array([s[1] for s in _STOPS])
_LUT = np.stack([np.interp(np.arange(_LUT_N) / _LUT_N, _xs, _cs[:, i]) for i in range(3)], axis=1).astype(np.float32)

_sieve = np.ones(65536, dtype=bool)
_sieve[:2] = False
for _i in range(2, 256):
    if _sieve[_i]:
        _sieve[_i * _i :: _i] = False
_SMALL_PRIMES = np.flatnonzero(_sieve)
_CHOIR_P = _SMALL_PRIMES[:16].astype(np.float64)
_CHOIR_LN = np.log(_CHOIR_P)
_CHOIR_W = _CHOIR_P**-0.5 / np.sum(_CHOIR_P**-0.5)
_CHOIR_RATE = TAU / (CYCLE_S * PHI * math.log(2.0))  # the voice of 2 takes 349 s
_ZN = np.arange(1, 8193, dtype=np.float64)
_ZLN = np.log(_ZN)
_ZSQ = _ZN**-0.5


def is_prime(n: int) -> bool:
    """Trial division, exact for n < 2**32."""
    if n < 65536:
        return n >= 2 and bool(_sieve[n])
    return not bool(np.any(n % _SMALL_PRIMES == 0))


def hardy_z(s: float) -> float:
    """Riemann-Siegel Z(s): real on the critical line, zero exactly at the zeta zeros."""
    a = s / TAU
    root = math.sqrt(a)
    n = min(int(root), len(_ZN))
    p = root - int(root)
    theta = 0.5 * s * math.log(a) - 0.5 * s - math.pi / 8.0 + 1.0 / (48.0 * s) + 7.0 / (5760.0 * s**3)
    z = 2.0 * float(np.sum(np.cos(theta - s * _ZLN[:n]) * _ZSQ[:n]))
    den = math.cos(TAU * p)
    if abs(den) < 1e-6:  # removable singularity at p = 1/4 and 3/4
        p += 1e-5
        den = math.cos(TAU * p)
    c0 = math.cos(TAU * (p * p - p - 1.0 / 16.0)) / den
    return z + (-1.0) ** (n - 1) * a**-0.25 * c0


def critical_height(count: float) -> float:
    """Height s on the critical line below which ``count`` zeros lie on average."""
    s = TAU * math.e * (count + 2.0)
    for _ in range(40):
        a = s / TAU
        step = (a * math.log(a) - a + 0.875 - count) / (math.log(a) / TAU)
        s -= step
        if abs(step) < 1e-10:
            break
    return s


def _frac(x: float) -> float:
    return x - math.floor(x)


def _ss(a: float, b: float, x: float) -> float:
    u = min(1.0, max(0.0, (x - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


def _hash01(v: np.ndarray) -> np.ndarray:
    h = np.sin(v.astype(np.float64) * 12.9898 + 78.233) * 43758.5453
    return (h - np.floor(h)).astype(np.float32)


def _build(xyz: np.ndarray) -> dict:
    n = len(xyz)
    p = xyz.astype(np.float64)
    mid = np.median(p, axis=0)
    r_mid = np.hypot(p[:, 0] - mid[0], p[:, 2] - mid[2])
    r0 = float(np.median(r_mid))
    if r0 < 1e-6:
        r0 = max(1e-6, float(np.max(r_mid)), float(np.ptp(p[:, 1])))
    y_lo, y_hi = np.percentile(p[:, 1], [2.0, 98.0])
    h = max(float(y_hi - y_lo), 0.25 * r0, 1e-6)
    e = np.clip((p[:, 1] - y_lo) / h, 0.0, 1.0)
    # The crown point sits over the tallest LEDs of the main cluster.
    high = (e > 0.7) & (r_mid < 2.0 * r0)
    c = np.median(p[high], axis=0) if np.count_nonzero(high) >= 8 else mid
    xn, zn = (p[:, 0] - c[0]) / r0, (p[:, 2] - c[2]) / r0
    rp = np.hypot(xn, zn)
    th = np.arctan2(zn, xn)
    tall = h / r0
    drop = (1.05 - e) * tall  # distance below the crown point, in plan-radius units

    # Damp only clusters far denser than the venue median, so they never blow out. The
    # count uses a wide ball, so the gain is smooth and equal to 1 on ordinary strands.
    dens = np.array([len(v) for v in cKDTree(p).query_ball_point(p, 0.2 * r0)], dtype=np.float64)
    damp = np.clip(2.5 * np.median(dens) / dens, 0.05, 1.0) ** 0.6

    rank = np.argsort(np.argsort(_hash01(np.arange(n) * 1.618 + 0.37)))
    dew_idx = np.flatnonzero(rank < min(1000, n // 4))  # the thousand petals, fewer on a small venue
    dew_h = _hash01(dew_idx * 2.399 + 5.1).astype(np.float64)

    # Square pyramid axes: the principal horizontal axes of the LEDs near the centre.
    core = np.stack([xn, zn], axis=1)
    inner = core[rp < 2.0]
    axes = np.linalg.eigh(np.cov(inner.T) + 1e-9 * np.eye(2))[1] if len(inner) > 2 else np.eye(2)

    bindu = np.exp(-((rp / 0.4) ** 2)) * np.clip((e - 0.55) / 0.35, 0.0, 1.0) ** 2
    f32 = np.float32
    dist = np.hypot(rp, drop)
    return {
        "xn": xn.astype(f32),
        "zn": zn.astype(f32),
        "e": e.astype(f32),
        "drop2": (drop * drop).astype(f32),
        "dist": dist.astype(f32),
        "dist_hi": float(dist.max()),
        "pitch": tall / (PHI * PHI),  # shell spacing: the strand height over phi squared
        "dome": (0.45 * (1.0 - np.exp(-((rp / 0.9) ** 2)))).astype(f32),  # the centre leads the ascent
        "meru": np.minimum(np.maximum(np.abs(core @ axes[:, 0]), np.abs(core @ axes[:, 1])), 2.5).astype(f32),
        "cos4": np.cos(4 * th).astype(f32),
        "sin4": np.sin(4 * th).astype(f32),
        "damp": damp.astype(f32),
        "ground": np.clip(1.0 - e * 9.0, 0.0, 1.0).astype(f32),  # the floor holds a steady ground plane
        "dew_idx": dew_idx,
        "dew_h": dew_h,
        "dew_T": np.array([5.0, 7.0, 11.0, 13.0])[(dew_h * 4).astype(int) % 4],
        "bindu": (bindu / max(float(bindu.max()), 1e-9)).astype(f32),
    }


def _lut(hue) -> np.ndarray:
    return _LUT[(np.asarray(hue) * _LUT_N).astype(np.int32) & (_LUT_N - 1)]


def _lotus(g: dict, t: float, rot: float, open_: float, sx: float, sz: float):
    """Petal shells around the crown. Returns distance, body, rim, crest and prime flag.

    A shell is the surface (k r)**2 + drop**2 = R**2 around the crown point. ``open_`` moves
    k from 1.1, a bud that hangs from the crown, to 0.7, an open bowl. One shell is born per
    breath. Along x, the position across a shell, the gap and the petal divide the shell
    close to the golden ratio and the rim sits at the outer face.
    """
    k = 1.1 - 0.4 * open_
    ax, az = g["xn"] - np.float32(sx), g["zn"] - np.float32(sz)
    rho = np.sqrt((ax * ax + az * az) * np.float32(k * k) + g["drop2"])
    turn = t / BREATH_S
    born = math.floor(turn)
    q = rho * np.float32(1.0 / g["pitch"]) - np.float32(turn - born)
    # Eight petals scallop each shell, and each shell sits half a petal round from the last.
    half = np.float32(math.pi / 2.0) * (q - np.float32(born % 2)) - np.float32(rot)  # rides with the shell
    lobe = g["cos4"] * np.cos(half) - g["sin4"] * np.sin(half)
    q = q + np.float32(0.42) * lobe * lobe
    j = np.floor(q)
    x = q - j  # 0 at the inner face of the shell, 1 at the outer face
    ji = j.astype(np.int64)
    lo = int(ji.min())
    nums = born - np.arange(lo, int(ji.max()) + 1)
    prime = np.array([1.0 if is_prime(int(v)) else 0.0 for v in nums], dtype=np.float32)[ji - lo]
    close = np.clip((1.0 - x) * np.float32(1.0 / 0.18), 0.0, 1.0)
    close *= close * (3.0 - 2.0 * close)  # the outer face fades over a second, not a frame
    body = np.clip((x - 0.30) * np.float32(1.0 / 0.14), 0.0, 1.0) * close
    rim = np.minimum(1.4 * np.exp(-(((x - 0.80) * np.float32(1.0 / 0.085)) ** 2)), 1.0)  # two or three LEDs at full
    crest = np.exp(-(((x - 0.82) * np.float32(1.0 / 0.035)) ** 2))  # one LED
    return rho, body, rim, crest, prime


def _yantra(g: dict, rise: float, fall: float):
    """The great triangles of the Sri Yantra as two solid pyramids, as in the Meru.

    Shiva is a pyramid with its point up that rises from the floor. Shakti is a pyramid with
    its point down that descends from the crown. ``rise`` and ``fall`` run 0 to 1. The two
    pass through each other, and the space they share grows from a point into the whole
    venue. Four contour lines ride inside Shiva and five inside Shakti: the nine triangles.
    Returns, for each, how far inside it an LED is (0 to 1) and its edge and contour lines.
    """
    k_m = 0.8 * g["meru"]
    du = np.float32(-0.2 + 2.5 * rise) - k_m - g["e"]  # depth inside Shiva
    dd = g["e"] - (np.float32(1.2 - 2.5 * fall) + k_m)  # depth inside Shakti
    in_up = np.clip(du * np.float32(1.0 / 0.05) + 0.5, 0.0, 1.0)
    in_dn = np.clip(dd * np.float32(1.0 / 0.05) + 0.5, 0.0, 1.0)
    line_up = np.maximum(np.exp(-((du * np.float32(1.0 / 0.04)) ** 2)), 0.5 * (0.5 + 0.5 * np.cos(np.float32(TAU / 0.30) * du)) ** 6 * in_up)
    line_dn = np.maximum(np.exp(-((dd * np.float32(1.0 / 0.04)) ** 2)), 0.5 * (0.5 + 0.5 * np.cos(np.float32(TAU / 0.24) * dd)) ** 6 * in_dn)
    return in_up, in_dn, line_up, line_dn


def render(xyz: np.ndarray, t: float, params: dict, ctx=None) -> np.ndarray:
    n = len(xyz)
    as_float = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_float else np.uint8)

    state = ctx.state if ctx is not None else {}
    xyz32 = np.ascontiguousarray(xyz, dtype=np.float32)
    key = hashlib.blake2b(xyz32.tobytes(), digest_size=8).digest()
    g = state.get("sahasrara")
    if g is None or g["key"] != key:
        g = _build(xyz32)
        g["key"] = key
        state["sahasrara"] = g

    def knob(name: str) -> float:
        return min(1.0, max(0.0, float(params.get(name, DEFAULTS[name]))))

    t = float(t)
    f32 = np.float32
    e = g["e"]

    # Prime chord: five decorrelated voices in [-1, 1] that never repeat.
    ang = np.mod(t * _CHOIR_RATE * _CHOIR_LN, TAU)
    choir = [float(np.sum(_CHOIR_W * np.cos(ang + TAU * np.mod(_CHOIR_P * PHI * (j + 1), 1.0)))) for j in range(5)]

    # Walk the critical line at a steady rate of zeros.
    z_raw = hardy_z(critical_height(0.2 + t / ZERO_S))
    z = math.tanh(0.7 * z_raw)
    at_zero = math.exp(-((z_raw / 0.55) ** 2))

    # Where we are in the cycle, in breaths.
    b = _frac(t / CYCLE_S) * CYCLE_BREATHS
    breath = 0.5 - 0.5 * math.cos(TAU * _frac(t / BREATH_S))
    yk = knob("yantra")
    w_rise = _ss(0.6, 1.2, b) * (1.0 - _ss(3.0, 4.2, b))
    w_union = _ss(15.2, 15.8, b) * (1.0 - _ss(18.0, 18.4, b)) * yk
    w_one = _ss(18.0, 18.4, b) * (1.0 - _ss(19.9, 20.0, b))
    w_lotus = _ss(2.9, 3.3, b) * (1.0 - _ss(17.2, 18.1, b))
    beat, drift, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, glimmer = params.get("_music_tail", (0.0, 0.0, 0.0))
    rot = TAU * _frac(t / (CYCLE_S * PHI**3)) + 0.5 * choir[2] + 0.18 * drift

    # Palette: magenta, rose and violet, with amber gold as the one accent. The crown hue
    # wanders from magenta to pink and the night hue from indigo to violet.
    pk = knob("palette")
    if pk > 0.0:
        heart_hue, night_hue = 0.89 + 0.095 * pk, 0.77
    else:
        heart_hue = 0.94 + 0.045 * math.sin(TAU * _frac(t / PALETTE_S) + 0.9 * choir[0])
        night_hue = 0.765 + 0.035 * choir[1]
    night = _LUT[int(night_hue * _LUT_N) & (_LUT_N - 1)]
    # A slow swell that leaves the bindu and crosses the venue, for the phases that fill it.
    swell = 0.93 + 0.07 * np.cos(f32(TAU) * (g["dist"] * f32(1.0 / 3.2) - f32(_frac(t / BREATH_S) + 0.12 * beat)))

    value = np.zeros(n, dtype=f32)  # perceptual value of the lit form
    rgb = np.zeros((n, 3), dtype=f32)  # its colour, already weighted by value squared

    if w_rise > 1e-3:
        # Ascent: one quiet light climbs to the crown, centre first, and leaves a soft wake.
        d = (f32(-0.1 + 1.7 * _ss(1.0, 3.0, b) + 0.045 * beat) - g["dome"] - e) * f32(1.0 / 0.07)
        head = np.exp(-(d * d))
        wake = 0.62 * np.exp(np.minimum(-d * f32(0.07 / 0.3), 0.0)) * (d > 0.0)
        v = f32(w_rise) * np.maximum(head, wake)
        col = _lut(f32(night_hue + 0.05) + f32(heart_hue - night_hue - 0.05) * e)
        col = col * (1.0 - head)[:, None] + GOLD * head[:, None]
        rgb += col * (v * v)[:, None]
        value = np.maximum(value, v)

    clear = None
    if w_union > 1e-3:
        # Union: Shiva rises in rose, Shakti descends in violet, and where they share space
        # the light is gold. The interlock holds at the half-way point, then gold fills all.
        go = 0.5 * _ss(15.3, 16.5, b) + 0.5 * _ss(17.3, 18.1, b)
        in_up, in_dn, line_up, line_dn = _yantra(g, min(1.0, go * (1.0 + 0.08 * z)), min(1.0, go * (1.0 - 0.08 * z)))
        both = in_up * in_dn
        up_wins = (in_up >= in_dn)[:, None]
        line = np.where(up_wins[:, 0], line_up, line_dn)
        fill = np.where(up_wins, np.array([1.0, 0.06, 0.3], dtype=f32), _LUT[int(_frac(night_hue + 0.07) * _LUT_N)])
        edge = np.where(up_wins, BLUSH, LILAC)
        col = fill * (1.0 - line)[:, None] + edge * line[:, None]
        col = col * (1.0 - both)[:, None] + GOLD * both[:, None]
        # Gold fades in by how much space the two share, never by dimming, so it stays amber.
        v = np.maximum(np.maximum(in_up, in_dn) * np.maximum(0.6, line), np.minimum(both * 4.0, 1.0) * f32(0.94 + 0.06 * at_zero))
        v = f32(w_union) * np.minimum(v, 1.0)
        rgb += col * (v * v)[:, None]
        value = np.maximum(value, v)
        clear = 1.0 - f32(w_union) * np.maximum(in_up, in_dn)  # the pyramids hide the petals

    if w_lotus > 1e-3:
        # Each shell pushes out first, then the eight tips curl around its edge.
        rot += 0.075 * echo + 0.055 * treble
        open_ = min(1.0, max(0.0, _ss(3.0, 8.0, b) + 0.07 * (breath - 0.5) + 0.05 * z))
        rho, body, rim, crest, prime = _lotus(
            g, t + 0.03 * beat * BREATH_S, rot, open_, 0.16 * choir[3], 0.16 * choir[4]
        )
        # The bloom pours down from the crown and reaches the floor and the far strands.
        reach = (g["dist_hi"] + 1.0) * _ss(2.9, 4.6, b)
        gain = np.clip((f32(reach) - rho) * f32(1.0 / 0.5), 0.0, 1.0) * f32(w_lotus)
        if clear is not None:
            gain *= clear
        _, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
        v = gain * np.maximum((0.86 + 0.035 * mid) * body, rim)
        mix = np.exp(-rho * f32(1.0 / 1.6))  # crown hue near the crown, violet far from it
        col = _lut(f32(night_hue + 0.07) + f32(heart_hue - night_hue - 0.07) * mix)
        col = col * (1.0 - rim)[:, None] + ROSE * rim[:, None]
        # Prime shells carry a thin gold crest, and only near the crown, so gold stays an accent.
        gilt = (prime * np.exp(-((rho * f32(1.0 / 1.7)) ** 2)))[:, None]
        tip = (crest * gain)[:, None]
        col = col * (1.0 - tip) + (BLUSH * (1.0 - gilt) + GOLD * gilt) * tip
        rgb += col * (v * v)[:, None]
        value = np.maximum(value, v)

    if w_one > 1e-3:
        # One light: every LED holds the same hue, which turns from gold through pink to
        # magenta. In the last breath the light withdraws into the bindu.
        turn_ = _ss(18.3, 19.2, b)
        one = GOLD + (ROSE - GOLD) * f32(min(1.0, 2.0 * turn_)) if turn_ < 0.5 else ROSE + (_LUT[int(0.9 * _LUT_N)] - ROSE) * f32(2.0 * turn_ - 1.0)
        back = (g["dist_hi"] + 1.0) * (1.0 - _ss(19.2, 19.95, b))
        v = f32(w_one) * swell * swell * np.clip((f32(back) - g["dist"]) * f32(1.0 / 0.6), 0.0, 1.0)
        rgb += one * (v * v)[:, None]
        value = np.maximum(value, v)

    # Night: every LED stays lit in deep violet, a little stronger along the floor.
    dark = f32(knob("glow") / 0.6) * (0.31 + 0.12 * g["ground"]) * (1.0 - np.minimum(value * 1.5, 1.0))
    rgb = rgb * f32((knob("bloom") / 0.85) ** 2) + night * (dark * dark)[:, None]

    # Dew: a thousand glints with prime periods of 5, 7, 11 and 13 seconds. Each is a
    # single LED at full warm white, laid over by max so a fading glint never greys a petal.
    dk = knob("dew") * (w_lotus * (1.0 - w_union) * _ss(4.5, 6.0, b) + w_one * (1.0 - _ss(19.2, 19.8, b)))
    if dk > 1e-3:
        tw = np.maximum(np.sin(TAU * np.mod((t + 0.14 * glimmer) / g["dew_T"] + g["dew_h"], 1.0)), 0.0) ** 8
        di = g["dew_idx"]
        rgb[di] = np.maximum(rgb[di], BLUSH * (min(1.0, dk / 0.6) * tw * tw).astype(f32)[:, None])

    # Bindu: the point at the crown. It never goes out and it flares at each zeta zero.
    a = np.minimum(g["bindu"] * f32(0.85 + 0.15 * breath + 0.5 * at_zero), 1.0)
    rgb = np.maximum(rgb, PEARL * (a ** 6)[:, None])

    rgb *= (g["damp"] * f32(255.0))[:, None]
    rgb = np.clip(rgb, 0.0, 255.0)
    rgb = np.where(rgb < 3.5, 0.0, np.maximum(rgb, 6.01)).astype(f32)  # nothing rests in the dither band
    if as_float:
        return rgb
    return np.rint(rgb).astype(np.uint8)
