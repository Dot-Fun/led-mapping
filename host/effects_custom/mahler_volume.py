"""Mahler's Jewel: a body of light and its polar body, which must pay for every squeeze.

Source: github.com/openai/math, family 087, "The symmetric Mahler conjecture and its equality cases",
"Symplectic Balls in Symmetric Polar Products" and "The Mahler Conjecture for General Convex Bodies"
(all 2026-09-22, machine-written and not yet checked outside OpenAI, read as raw research data).

What the result unlocks, if it holds. Every convex body K = -K has a polar body K°. Press K thin in
one direction and K° grows long in that direction, so the two cannot both be small. How small their
volume product can be was known exactly only up to dimension 3. The papers claim the exact floor in
every dimension, |K| |K°| >= 4^n / n!, and that only linear images of Hanner polytopes stand on it
(in R^3: the cube and the octahedron, each the polar of the other). That makes an exact uncertainty
rule for shape. The papers draw from it the sharp bound for a function and its Legendre transform
and a symplectic ball of capacity 4 inside every position-momentum box K x K°. (My own two-line
derivation, not in the papers: with Minkowski's first theorem it also gives lambda_1(K, L) *
lambda_1(K°, L*) <= (n!)^(1/n) for every lattice L and every norm, the sharp form of Mahler's 1939
transference bound.) The mode draws the symmetric theorem in R^3, where the floor is 32/3.

What each part of the picture is:

  * Two solid bodies of light share one centre, the heart of the strand forest. One is K, the unit
    ball of the l_p norm pushed through a linear map S. The other is its polar K°: the unit ball of
    the dual norm (1/p + 1/q = 1) pushed through the inverse map. An LED inside K only takes K's hue
    and an LED inside K° only takes the hue of K°. Each body has a skin: where its surface crosses a
    wire, a short run at full drive in that body's own hue. The inside is dimmer, so the outline of
    each body can be traced from strand to strand, also where it lies inside the other.
  * The squeeze and the pay-back. S presses the pair along one axis after another, a new one every
    8 seconds, each leaning 37 to 70 degrees from the upright. Where K is pressed thin, K° is pulled
    long by the same factor, so K° pokes out of K as two caps and K wraps it as a tilted belt, or the
    other way round. A slow dilation does the same to their
    size: K shrinks into the heart while K° swells to hold it, then they change places. None of this
    changes the product |K| |K°|: the two determinants cancel. That freedom is why the theorem speaks
    of linear images.
  * One body thins, so the other fills the room. The unit of length is free (polar bodies stay polar
    when it changes), and the mode sets it each frame so that K and K° together hold the same share
    of the LEDs near the heart. The venue keeps its brightness while the two trade places.
  * The floor. Only the shape parameter 1/p changes the product. It wanders between the ball (1/p =
    1/2, where the product is largest) and the two ends, the cube and the octahedron. The mode
    computes the product exactly each frame from Gamma functions. Far from the floor the bodies are
    dough: soft skins and large squeezes that never rest. As the product falls to exactly 32/3 the
    squeezes die away, the skins harden to facets, and a cube stands round an octahedron. Six pearls
    light where the points of the octahedron touch the faces of the cube. That is the equality case:
    the trade has a floor, and this is what stands on it.
  * The cube stands on a corner, so no face of either body lies level, and the whole figure turns
    about the upright while it leans a little this way and that. Its depth reads from every side.
    K = -K, so two people on opposite sides see mirror images.
  * The venue's own proportions are one more linear map: the figure is as wide and as tall as the
    main mass of LEDs, so the bodies together fill most of it. The mode needs only the positions of
    the LEDs. It uses no scan data and no viewpoint.
  * The fixtures far from the forest (tent, stairs, art space, ground lines) carry the trade. Each
    is split along its own length: K° holds the end nearer the heart and K the far end. A bright bead
    marks where they meet. It slides out along the fixture as K° reaches further toward it, and back
    as K does, so a guest beside a fixture sees the trade happen there.

Colour. Polarity is an involution, and so is the complement of a hue. K takes the hue h - s/2 and K°
takes h + s/2 in OKLab. The separation s is 180 / phi = 111 degrees at the ball, the closest the two
come, and opens to 180 degrees at the floor: exact complements. Where the bodies overlap, each place
leans to the hue of the body whose skin is nearer, so a body that lies inside the other still shows
its own colour. On the floor the octahedron lies wholly inside the cube and shows its full hue, the
complement of the cube round it. Pearl is the sum of two complementary lights, and it is the only
white. The anchor h steps by the golden angle each palette epoch, and each new shape adds up to a
quarter turn of its own, always by rotation. Lighter hues are driven lower so none outshines another.
The ground, every LED that no body holds, glows at about a quarter drive in the complement of the body
that is outer along its ray from the heart. On the floor, where the two bodies are complements, that is
the hue of the inner body, so the piece keeps to two hues. Each body keeps one hue and stands well above
a ground that is plainly lit but never its own colour. The pair and its ground turn round the whole
wheel together. Output is linear light.

The golden ratio does the timing and the placing: a squeeze stretches by phi^1.5 to phi^2.4, the
dilation is a power of phi, squeeze axes step round by the golden angle, the hue anchor steps by the
golden angle, the closest hue separation is 180 / phi, and every period is a power of phi times
another. Body shapes, squeeze axes and strengths come from hashes of unbounded epoch numbers of the
wall clock, so no evening repeats another.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _load_extras():
    name = "ledmap_scene_extras"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("_scene_extras.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


_EXTRAS = _load_extras()

NAME = "Mahler's Jewel"
DESCRIPTION = (
    "A glowing body in the heart of the venue is pressed and pulled like dough, and a second body of another "
    "colour swells the other way to pay for it. When their product reaches its floor the two harden into a "
    "turning cube round an octahedron, with six pearls where they touch. It never repeats."
)
DEFAULTS = {
    "speed": 1.0,
    "squeeze": 0.8,
    "pearls": 0.8,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_GOLDEN_DEG = 360.0 / (_PHI * _PHI)  # 137.5 degrees
# The venue cache lives here, not in ctx.state: Studio clears ctx.state each time a controller drops or returns.
_LIVE: dict[str, Any] = {}

_BODY_S = 8.0 * _PHI**3  # 33.9 s: the shape moves to a new 1/p, then rests there
_MOVE = 0.55  # share of a shape epoch spent moving
_LEAD = 0.18  # share of an epoch by which the squeezes return before the shape leaves the floor
_PRESS_S = _BODY_S / _PHI**3  # 8.0 s between two squeezes, so the shape changes plainly inside ten seconds
_PRESS_LIFE = 2.0  # a squeeze lasts two slots: as it fades the next has grown by as much, so the dough never rests
_PALETTE_S = _BODY_S * _PHI  # 54.8 s: the hue anchor steps by the golden angle
_SPIN_S = _BODY_S * _PHI  # 54.8 s for one turn of the figure, so the bodies plainly move inside two seconds
_P_MIN = 32.0 / 3.0  # 4^3 / 3!
_P_MAX = (4.0 * math.pi / 3.0) ** 2  # the ball
_GRID = 129  # values of 1/p at which the norm tables are kept
_SEP_MIN = 180.0 / _PHI  # 111 degrees between the hues of the two bodies at the ball. On the floor it is 180
_FILL = 0.5  # share of the LEDs near the heart that lie in one body or the other
_GROUND = 0.25  # drive of the ground, the LEDs that no body holds: well below the bodies, never near black
_OLIVE = 108.0  # yellow-green, which dims to olive
_PEARL = np.array([1.0, 1.0, 1.0], dtype=np.float32)
_SKIN_AT = 0.96  # the gauge value at the middle of a skin
_REACH = 0.9  # log ratio of the two gauges at which a fixture counts as reached
_PEARL_R = 0.4  # radius of a pearl in units of the figure
_RAMP = np.linspace(0.0, 1.0, 256)
# The cube at rest: its three axes lean equally, so one corner points straight up.
_ON_CORNER = np.array([[math.sqrt(2.0 / 3.0) * math.cos(a), 1.0 / math.sqrt(3.0), math.sqrt(2.0 / 3.0) * math.sin(a)] for a in (0.0, _TWO_PI / 3.0, 2.0 * _TWO_PI / 3.0)]).T

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB: the most saturated light the LEDs make at each hue.

    Hues lighter than `lightness` are driven lower, so cyan and green do not outshine red and blue.
    Gold keeps more of its drive, because gold under 80% is ochre, and green gives up a little more.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    cap = lightness + 0.07 * np.exp(-np.square((hue - 92.0) / 22.0)) - 0.05 * np.exp(-np.square((hue - 142.0) / 20.0))
    rgb = rgb * np.minimum(1.0, (cap / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.84)


def _at_hue(deg: Any) -> np.ndarray:
    """Colour of a hue angle (scalar or array), interpolated between table entries."""
    u = np.asarray(deg, dtype=np.float64) % 360.0 * 2.0
    i = np.floor(u).astype(np.intp)
    f = (u - i)[..., None]
    return _VIVID[i % 720] * (1.0 - f) + _VIVID[(i + 1) % 720] * f


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _s1(a: float, b: float, x: float) -> float:
    """Smoothstep of one number."""
    u = min(1.0, max(0.0, (x - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


@functools.lru_cache(maxsize=512)
def _h01(tag: str, k: int) -> float:
    """Hash of an epoch number to [0, 1). The number is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _turn(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Phase in radians of a slow cycle, reduced in float64 so months of uptime lose no precision."""
    return _TWO_PI * math.fmod(tt / period_s + offset, 1.0)


def _sway(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Slow drift in [-1, 1] from two cycles a golden ratio apart, so it never repeats."""
    return 0.5 * (math.sin(_turn(tt, period_s, offset)) + math.sin(_turn(tt, period_s * _PHI, 2.4 * offset)))


def _target(k: int) -> float:
    """Where the shape rests in epoch k, as 1/p: the cube or the octahedron, the ball, or a body between."""
    pick, x = _h01("body", k), _h01("body-p", k)
    if pick < 0.44:
        return float(x < 0.5)
    if pick < 0.56:
        return 0.5
    return 0.1 + 0.8 * x


def _move(tt: float) -> tuple[int, float]:
    """The shape epoch at time tt, and how far its move has gone: an ease from 0 to 1, then rest."""
    k = math.floor(tt / _BODY_S)
    f = min(1.0, (tt / _BODY_S - k) / _MOVE)
    return k, f * f * f * (f * (6.0 * f - 15.0) + 10.0)


def _body(tt: float) -> float:
    """The shape at time tt as 1/p. It moves to the epoch's target, then rests exactly on it."""
    k, f = _move(tt)
    s0, s1 = _target(k - 1), _target(k)
    return s0 + (s1 - s0) * f


def _volume(s: float) -> float:
    """Volume of the unit ball of the l_p norm in R^3, with s = 1/p."""
    return (2.0 * math.gamma(1.0 + s)) ** 3 / math.gamma(1.0 + 3.0 * s)


def _deficit(s: float) -> float:
    """(|K| |K°| - 32/3) scaled so the ball is 1. It is 0 exactly at the cube and the octahedron."""
    return min(1.0, max(0.0, (_volume(s) * _volume(1.0 - s) - _P_MIN) / (_P_MAX - _P_MIN)))


def _loose(tt: float) -> float:
    """How freely the pair is squeezed, 0 to 1. It is 0 while the shape rests on the floor.

    It changes more slowly than the shape does, and it starts to return six seconds before the shape leaves.
    """
    k = math.floor(tt / _BODY_S)
    x = tt / _BODY_S - k
    if x < _MOVE:
        a, b, f = k - 1, k, _s1(-_LEAD, _MOVE, x)
    else:
        a, b, f = k, k + 1, _s1(1.0 - _LEAD, 1.0 + _MOVE, x)
    la, lb = (_s1(0.0, 0.5, _deficit(_target(j))) for j in (a, b))
    return la + (lb - la) * f


def _norm_grid() -> np.ndarray:
    """(1 + x^p)^(1/p) for x in [0, 1], on a grid of 1/p: the l_p norm of (1, x). At 1/p = 0 it is the maximum."""
    grid = _LIVE.get("norms")
    if grid is None:
        x = np.linspace(0.0, 1.0, 513)
        rows = [np.ones(513)]
        with np.errstate(divide="ignore"):
            rows += [np.exp(s * np.log1p(np.exp(np.log(x) / s))) for s in np.linspace(0.0, 1.0, _GRID)[1:]]
        grid = _LIVE["norms"] = np.concatenate([np.stack(rows), np.stack(rows)[:, -1:]], axis=1).astype(np.float32)
    return grid


def _norm_table(s: float) -> np.ndarray:
    grid = _norm_grid()
    g = s * (_GRID - 1)
    i = min(int(g), _GRID - 2)
    return grid[i] + (grid[i + 1] - grid[i]) * np.float32(g - i)


def _lp(v: np.ndarray, table: np.ndarray) -> np.ndarray:
    """l_p norm of each row of |v| (three columns), by two table lookups."""
    out = v[:, 0]
    for c in (1, 2):
        big = np.maximum(out, v[:, c])
        pos = np.minimum(out, v[:, c]) / np.maximum(big, np.float32(1e-9)) * np.float32(512.0)
        i = pos.astype(np.intp)
        lo = table[i]
        out = big * (lo + (table[i + 1] - lo) * (pos - i))
    return out


def _spin(tt: float, twist: float = 0.0) -> np.ndarray:
    """The turn of the figure: round the upright, with a lean that sways. Its columns are the axes of the cube."""
    a, b, c = _turn(tt, _SPIN_S), 0.32 * _sway(tt, _SPIN_S / _PHI, 0.3), 0.32 * _sway(tt, _SPIN_S / _PHI**2, 0.8)
    a += twist
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cb, -sb], [0.0, sb, cb]])
    rz = np.array([[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]])
    return ry @ rx @ rz @ _ON_CORNER


def _press(tt: float, amount: float) -> tuple[np.ndarray, np.ndarray]:
    """The linear map S that squeezes K at time tt, and its inverse, which does the opposite to K°."""
    m = np.zeros((3, 3))
    k = math.floor(tt / _PRESS_S)
    for j in (k - 1, k):
        age = (tt / _PRESS_S - j) / _PRESS_LIFE
        if 0.0 < age < 1.0:
            # Axes step round by the golden angle and lean 37 to 70 degrees from the upright. A pressed body is
            # then a tilted slab: its skin crosses each strand at its own height, never level and never upright.
            az, z = _TWO_PI * math.fmod(j / (_PHI * _PHI), 1.0), 0.35 + 0.45 * _h01("axis", j)
            e = np.array([math.sqrt(1.0 - z * z) * math.cos(az), z, math.sqrt(1.0 - z * z) * math.sin(az)])
            size = math.log(_PHI) * (1.5 + 0.9 * _h01("size", j)) * (1.0 if _h01("sign", j) < 0.5 else -1.0)
            m += size * math.sin(math.pi * age) ** 2 * (np.outer(e, e) - np.eye(3) / 3.0)
    # The wobble of the dough: a small squeeze along an axis that goes round.
    w = _turn(tt, _BODY_S * math.sqrt(_PHI), 0.4)
    e = np.array([math.cos(w), 0.5 * math.sin(2.0 * w), math.sin(w)])
    m += 0.12 * math.sin(_turn(tt, _BODY_S / _PHI**2.5)) * (np.outer(e, e) - np.eye(3) / 3.0)
    grow = 0.6 * math.log(_PHI) * _sway(tt, _BODY_S * _PHI, 0.7)  # K shrinks while K° swells, then they change places
    vals, vecs = np.linalg.eigh(m * amount)
    vals += grow * amount
    return (vecs * np.exp(vals)) @ vecs.T, (vecs * np.exp(-vals)) @ vecs.T


def _build(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    n = len(pts)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0

    # The heart of the main mass of LEDs, and the size of the figure: as wide and as tall as that mass,
    # so the bodies together fill most of it.
    centre = np.median(pts, axis=0)
    for _ in range(8):
        d = np.linalg.norm(pts - centre, axis=1)
        centre = np.median(pts[d <= np.percentile(d, 60.0)], axis=0)
    d = np.linalg.norm(pts - centre, axis=1)
    mass = np.abs(pts[d <= np.percentile(d, 60.0)] - centre)
    wide = max(0.88 * 0.5 * float(np.percentile(mass[:, 0], 90.0) + np.percentile(mass[:, 2], 90.0)), 6.0 * pitch)
    tall = float(np.clip(0.95 * np.percentile(mass[:, 1], 90.0), 0.5 * wide, wide))
    x0 = ((pts - centre) / np.array([wide, tall, wide])).astype(np.float32)
    rho = np.linalg.norm(x0, axis=1)
    far = _ss(1.9, 2.6, rho).astype(np.float32)  # 0 where the bodies live, 1 on the fixtures beyond them

    counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    far_idx = np.flatnonzero(far > 0.0)
    near_idx = np.flatnonzero(far == 0.0)
    near_idx = near_idx[np.lexsort(x0[near_idx].T)]  # ordered by place, so the sample below ignores LED order

    # Each fixture beyond the forest is one connected run of LEDs. It gets a place along its own length:
    # -1 at the end nearer the heart, +1 at the far end.
    along = np.zeros(len(far_idx), dtype=np.float32)
    if len(far_idx) > 2:
        fp = pts[far_idx].astype(np.float64)
        pairs = cKDTree(fp).query_pairs(6.0 * pitch, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(fp), len(fp)))
        label = connected_components(graph, directed=False)[1]
        for lab in np.unique(label):
            m = label == lab
            q = fp[m] - fp[m].mean(axis=0)
            u = q @ np.linalg.eigh(q.T @ q)[1][:, -1]  # place along the fixture's longest axis
            span = float(np.abs(u).max())
            if span > 1e-9:
                r = rho[far_idx][m]
                along[m] = u / span * (1.0 if float(np.dot(u, r - r.mean())) >= 0.0 else -1.0)
    return {
        "key": key,
        "ref": None,
        "x0": x0,
        "far_idx": far_idx,
        "probe": near_idx[:: max(1, len(near_idx) // 800)],
        "far": far[far_idx],
        "along": along,
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0))[:, None],
    }


def _palette(tt: float, near_floor: float) -> tuple[np.ndarray, np.ndarray]:
    """256 colours from K's hue through the middle hue to the hue of K°, and the 256 complements, for the ground."""
    m = math.floor(tt / _PALETTE_S)
    step = _s1(0.0, 0.45, tt / _PALETTE_S - m)
    anchor = 360.0 * math.fmod(m / (_PHI * _PHI), 1.0) + _GOLDEN_DEG * step + 16.0 * _sway(tt, _BODY_S / _PHI, 0.31)
    # Each shape brings a turn of its own, so two visits to the floor do not wear the same pair of hues.
    k, f = _move(tt)
    anchor += 90.0 * (_h01("hue", k - 1) + (_h01("hue", k) - _h01("hue", k - 1)) * f)
    sep = _SEP_MIN + (180.0 - _SEP_MIN) * near_floor
    hues = anchor + sep * (_RAMP - 0.5)
    # Hues spread away from yellow-green toward gold and emerald, so the palette passes through it quickly.
    hues += 17.0 * np.sin(math.pi * np.clip((np.mod(hues - _OLIVE + 180.0, 360.0) - 180.0) / 60.0, -1.0, 1.0))
    # The ground takes the complement of each colour. A warm ground is driven harder, because dim orange and
    # yellow read as brown.
    back = anchor + sep * (_RAMP - 0.5) + 180.0
    back += 17.0 * np.sin(math.pi * np.clip((np.mod(back - _OLIVE + 180.0, 360.0) - 180.0) / 60.0, -1.0, 1.0))
    warm = np.exp(-np.square((np.mod(back - 75.0 + 180.0, 360.0) - 180.0) / 45.0))
    ground = _at_hue(back) * (_GROUND + 0.1 * warm)[:, None]
    return _at_hue(hues).astype(np.float32), ground.astype(np.float32)


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Mahler's Jewel onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    squeeze = float(np.clip(params.get("squeeze", DEFAULTS["squeeze"]), 0.0, 1.5))
    pearls = float(np.clip(params.get("pearls", DEFAULTS["pearls"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))

    topo = _LIVE.get("topo")
    if topo is None or topo["ref"] is not xyz:  # the engine passes one array per scene, so hashing every frame is waste
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
        if topo is None or topo["key"] != key:
            topo = _LIVE["topo"] = _build(pts, key)
        topo["ref"] = xyz

    # ── The pair: K = S R B_p and its polar K° = S^-1 R B_q, as gauges at every LED ──────────────────
    s = _body(tt)
    deficit = _deficit(s)
    loose = _loose(tt)
    press, release = _press(tt, squeeze / 0.8 * loose)
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    # Reciprocal breathing keeps the two figures polar to one another.
    breath = 1.0 + 0.075 * beat
    press *= breath
    release /= breath
    spin = _spin(tt, 0.12 * swell + 0.03 * treble + 0.065 * echo)
    in_k = np.abs(topo["x0"] @ (release @ spin).astype(np.float32))  # coordinates in K's own frame
    in_ko = np.abs(topo["x0"] @ (press @ spin).astype(np.float32))
    g_k, g_ko = _lp(in_k, _norm_table(s)), _lp(in_ko, _norm_table(1.0 - s))
    # The unit of length is free: polar bodies stay polar when it changes. It is set each frame so that the
    # two bodies together hold a fixed share of the LEDs. When one body thins, the other must fill the room.
    probe = topo["probe"]
    unit = 1.0
    if len(probe):
        reach = np.sort(np.minimum(g_k[probe], g_ko[probe]))
        # The mean of a band round the quantile, not one sample, so the unit does not jump when two LEDs swap rank.
        kth, band = int(_FILL * (len(probe) - 1)), max(1, len(probe) // 20)
        unit = float(np.clip(reach[max(0, kth - band): kth + band + 1].mean(), 0.5, 2.0))
        g_k *= np.float32(1.0 / unit)
        g_ko *= np.float32(1.0 / unit)

    # ── Glass bodies: dough far from the floor, facets on it ─────────────────────────────────────────
    soft = 0.06 + 0.1 * max(_s1(0.0, 0.3, deficit), _s1(0.0, 0.5, loose))  # half the thickness of a skin, in units of the figure
    k_in = _ss(1.0 + soft, 1.0 - soft, g_k)
    ko_in = _ss(1.0 + soft, 1.0 - soft, g_ko)
    level = np.maximum(k_in * (0.55 + 0.2 * _ss(0.4, 0.85, g_k)), ko_in * (0.55 + 0.2 * _ss(0.4, 0.85, g_ko)))
    near_floor = (1.0 - deficit) ** 0.75
    # Place on the hue axis: 0 is K's hue, 1 the hue of K°. Each body wears its one hue on every strand. Where
    # the two overlap, a place takes the hue of the body that is inner along its ray from the heart. Both
    # gauges grow in step along a ray, so their ratio, and the choice, holds along the whole ray: the inner body
    # shows whole, with the outer one round it. On the floor that is the octahedron inside the cube.
    hk, hko = _ss(1.12 + soft, 1.0 - soft, g_k), _ss(1.12 + soft, 1.0 - soft, g_ko)  # wider than the light, so a skin keeps its hue
    k_inner = _ss(-0.3, 0.3, np.log(np.maximum(g_k, 1e-6) / np.maximum(g_ko, 1e-6)))
    side = hko - hk * hko * k_inner
    # Skins: where the surface of a body crosses a wire, a short run at full drive in that body's own hue.
    # The outline of each body can be traced from strand to strand, also where it lies inside the other.
    bass, _, _ = params.get("_audio", (0.0, 0.0, 0.0))
    thin = np.float32(-1.0 / ((0.04 + 0.6 * soft) * (1.0 + 0.09 * bass)) ** 2)
    skin_k, skin_ko = np.exp(np.square(g_k - _SKIN_AT) * thin), np.exp(np.square(g_ko - _SKIN_AT) * thin)
    level = np.maximum(level, np.maximum(skin_k, skin_ko))

    # The far fixtures carry the trade. Each one is split along its own length: K° holds the end nearer the
    # heart and K the far end. A bright bead marks the place where they meet, and it slides out along the
    # fixture as K° reaches further toward it and back as K does.
    fi = topo["far_idx"]
    if len(fi):
        gk, gko, w = g_k[fi], g_ko[fi], topo["far"]
        meet = 0.7 * np.tanh(np.log(np.maximum(gk, 1e-6) / np.maximum(gko, 1e-6)) * np.float32(1.0 / _REACH))
        # Far beads trail the exchange of volume, with less travel at either end.
        meet += np.float32(0.13 * (beat - echo)) * (1.0 - np.square(meet / 0.7))
        off = topo["along"] - meet
        side[fi] += w * (_ss(0.3, -0.3, off) - side[fi])  # a short hand-over, so the fixture shows two hues, not a ramp
        # The light of a fixture comes in over a short distance, or its hue and the ground would mix to grey.
        level[fi] += _ss(0.0, 0.4, w) * (0.5 + 0.45 * np.exp(np.square(off) * np.float32(-1.0 / 0.3**2)) - level[fi])

    colours, ground = _palette(tt, near_floor)
    rgb = colours.take((side * np.float32(255.0)).clip(0.0, 255.0).astype(np.intp), axis=0)
    rgb *= level[:, None]
    # The ground on each ray is the complement of the body that is outer along it. On the floor that is the hue
    # of the inner body, so the piece keeps to two hues. The ground leaves a body fast, or the hues grey.
    rgb += ground.take((k_inner * np.float32(255.0)).clip(0.0, 255.0).astype(np.intp), axis=0) * np.square(np.square(1.0 - level))[:, None]

    # ── The floor: six pearls where the points of the octahedron touch the faces of the cube ─────────
    lock = min(1.0, pearls / 0.8) * _s1(0.07, 0.0, deficit) * (1.0 - loose) ** 2
    if lock > 0.0:
        v = (in_k if s < 0.5 else in_ko) * np.float32(1.0 / unit)  # the frame of the cube
        d2 = np.square(v).sum(axis=1) + 1.0 - 2.0 * v.max(axis=1)  # squared distance to the nearest face centre
        # A pearl has a narrow edge: dim pearl light is grey, so it is at full drive or absent.
        pearl = (_ss(0.3, 0.7, np.exp(d2 * np.float32(-1.0 / _PEARL_R**2))) * np.float32(lock))[:, None]
        rgb = np.maximum(rgb * (1.0 - pearl), _PEARL * pearl)

    # ── Dense-cluster damping and a clean dark floor ────────────────────────────────────────────
    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
