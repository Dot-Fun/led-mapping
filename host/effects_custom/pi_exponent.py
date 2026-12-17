"""Approach: every wire is the number line under an endless zoom toward pi, a point that no fraction ever hits.

Source: github.com/openai/math, family 017, "The irrationality exponent of pi is 2" (2026-09-24), a
machine-written manuscript not yet checked outside OpenAI, read here as raw research data. It claims:
for every nu > 2 only finitely many fractions satisfy |pi - p/q| < q^-nu. The best bound proved before
it was an exponent near 7.1.

What that unlocks, if it holds. Zoom toward pi and fractions keep turning up that look like hits. The
old bound could not say how long such a look-alike might hold: for all anyone could prove, a fraction
that fractions of its size should leave by depth D might stay glued to pi down to depth 3.5 D. With
exponent 2 it comes free by depth D plus a vanishing part of D. Every near-hit shows itself as a miss,
soon, at every scale, and that miss, enlarged, is the whole next problem. Inside mathematics this settles the Flint Hills series
(the sum of 1 / (n^3 sin^2 n) converges) and its family. No use outside mathematics is claimed here.

What each part of the light is:

  * A piece of wire is a stretch of the number line with pi on it. The wires are cut by LED order into
    pieces of 89 and 144 LEDs in the order of the Fibonacci word, so no two neighbours repeat a rhythm.
  * The star, a still white point at the golden section of each piece, is pi.
  * The flow is the zoom. An LED at distance u from its star shows the number at distance u * e^-D
    from pi, and D grows all the time, so everything streams away from the star and widens as it goes.
  * A tick is a fraction that tries to hit pi: a convergent of its continued fraction or one of the
    fractions between two convergents. They are pi's own, from 1,000 digits (22/7 and 355/113 are among
    the first). Ticks on the two wings of a star are the fractions below pi and those above it.
    Where pi is nearly rational the ticks stand evenly, like a ruler.
  * Warmth is how deep an LED lies inside the Ford circle of a fraction on show: the circle that
    stands on the number line at p/q with diameter 1/q^2. No two Ford circles overlap, and none
    contains pi. A wing is one long run of colour that swells where a circle passes through it.
  * A flood is a great near-miss: a fraction many times closer to pi than its denominator promises,
    so its circle looks, from far off, as if it sat on pi. Only such a circle floods hot coral-pink.
    The star glows with it, and the flood spreads along the wing on the fraction's side. The flood
    holds for a stretch of zoom that grows as twice the logarithm of the next partial quotient,
    which is the quantity the theorem bounds. Then a bright tick leaves the star, the flood pales
    to white round it and runs off with it, and finer ticks rise behind it. The tick always leaves.
    That release is the theorem.
  * Neighbourhoods of wires share one depth, and each neighbourhood has its own, so a flood arrives as
    a patch of the venue, in another place each time. Depths drift apart at rates set by the golden
    ratio, so the patches never come round in the same order.

Not shown: how the proof works (the interpolation determinant and its two bounds). The picture shows
the statement and what follows from it.

Colour, in OKLab and linear light (the controllers run with gamma correction off). A fraction falls
short of pi or overshoots it, so the two wings take two neighbouring hues of one cool family: cyan
below pi, azure above it. The resting wire is that family at a fifth to two fifths of full drive, a
little brighter inside the circles, and each tick is a full-drive bead of its wing's own hue. Colour is
heat, and heat is closeness: only a great near-miss turns a wing hot, round through violet, magenta and
rose to hot coral-pink at full drive, the true complement of the resting cyan, so a flood stands out
from the field by hue as well as by light. The flood eases in over about three seconds of zoom, so it
sweeps a region rather than pumping the venue. The heart of a flood pales toward white, the colour of
the star: the fraction all but reaches pi. There is no gold, because nothing here is ever the true
value: a near-miss is only hot. White belongs to the stars and the hearts.

The golden ratio: piece lengths follow the Fibonacci word, each star stands at the golden section of
its piece, and the neighbourhoods' zoom rates and the palette's two slow drifts stand in golden ratio.
It is also the subject's extreme case: fractions approach the golden ratio worse than any other number,
so a wire zooming toward it would never flood.

Scan data: a star is placed on an LED that the solver measured, never on an interpolated one.

Nothing loops within a night. One pass through pi's 965 levels takes about an hour and a quarter for each
neighbourhood, and the neighbourhoods drift against each other, so the venue as a whole never returns.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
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

NAME = "Approach"
DESCRIPTION = (
    "Every wire is the number line under an endless zoom toward pi. A white star on each piece of wire stays "
    "still while cyan bands and bright ticks, pi's own fractions, pour away from it both ways. Now and then a patch "
    "of wires floods hot coral-pink that seems to settle on its stars, then slides off: no fraction ever lands."
)
DEFAULTS = {
    "speed": 1.0,
    "flood": 0.6,
    "ticks": 0.4,
    "stars": 0.8,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_GEO: dict[str, Any] = {}  # venue cache at module level: Studio clears ctx.state when a controller drops

_DIGITS = 1000  # digits of pi: they fix 965 levels of its continued fraction
_FOCUS = 6.0  # height of the sampled points above the wire, in LEDs: the soft focus of the warmth
_ROWS = 0.6 * 1.52 ** np.arange(12)  # distances from the star, in LEDs, at which warmth is tabulated
_RES_W = 12  # warmth samples per neper of depth
_RES_T = 48  # tick samples per neper
_MIPS = 7  # tick widths, each wider by sqrt(2)
_TICK_0 = 0.04  # narrowest tick, in nepers
_SOFT = 0.35  # nepers of depth over which warmth edges are softened
_EASE = 0.6  # nepers of depth over which a flood's edges are softened
_FADE_IN, _FADE_OUT = 1.0, 2.0  # nepers of depth over which a flood glows on before its circle and fades after it
_ZOOM = 0.5  # nepers of depth a second: a band at 20 LEDs from its star moves 10 LEDs a second
_LONG, _SHORT = 144, 89  # piece lengths in LEDs
_PATCH = 7  # pieces in a neighbourhood: a flood takes a whole region
_STAR_GAP = 0.6  # LEDs: nearer its star than this, an LED shows the depth at this distance
_EDGE = (-0.7, 2.2)  # log height in a Ford circle: from just outside its rim to deep inside, where it is at its warmest
_STAR_AT = 0.8  # warmth above pi itself at which a star starts to glow hot
_HEART = 0.3  # how far past 1 the warmth table runs in the heart of a great circle
_GREAT = 7.5  # a fraction this many times closer than its denominator promises may flood its circle

_FLOOD = np.array([1.0, 0.2, 0.26], dtype=np.float32)  # hot coral-pink
_HOT = np.array([1.0, 0.82, 0.78], dtype=np.float32)  # the heart of a flood, nearly the white of the star
_WHITE = np.array([1.0, 1.0, 1.0], dtype=np.float32)

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])

_FLOOD_LAB = np.cbrt(_FLOOD.astype(np.float64) @ _RGB_LMS.T) @ _LMS_LAB.T
_FLOOD_HUE = math.degrees(math.atan2(_FLOOD_LAB[2], _FLOOD_LAB[1])) % 360.0  # about 13 degrees
_HUE_LO, _HUE_STEP = 170.0, 0.25
_BELOW, _ABOVE = 200.0, 232.0  # hues of the two wings, one cool family: cyan below pi, azure above it


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _wheel(lightness: float, lo: float, hi: float, step: float) -> np.ndarray:
    """Most saturated linear RGB at even steps of OKLab hue from lo to hi degrees. Light hues are driven lower."""
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(lo, hi, step)
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1).astype(np.float32)


_HUE_AT = np.arange(_HUE_LO, _FLOOD_HUE + 361.0, _HUE_STEP)
_VIVID = _wheel(0.86, _HUE_LO, _FLOOD_HUE + 361.0, _HUE_STEP)
# The flood is paler and brighter than the wheel's own red, so the end of the wheel leads into it.
_w = np.clip((28.0 - np.abs(_HUE_AT - (_FLOOD_HUE + 360.0))) / 16.0, 0.0, 1.0)[:, None].astype(np.float32)
_VIVID = _VIVID * (1.0 - _w) + _FLOOD * _w
_RAMP = np.linspace(0.0, 1.0, 256)
# The way round the wheel is measured in light, not in degrees, so no LED jumps as it swings through magenta.
_ARC = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(_VIVID.astype(np.float64), axis=0)).max(axis=1) + 1e-6)])
_ARC_FLOOD = float(_ARC[int((_FLOOD_HUE + 360.0 - _HUE_LO) / _HUE_STEP)])
_ARC_STEP = _ARC_FLOOD / 4096.0
_WHEEL_AT = _VIVID[np.searchsorted(_ARC, np.arange(4097) * _ARC_STEP)]  # the wheel again, at even steps of light
# How far along the way to the flood colour a wing has turned at each flood amount: half straight, half eased.
_SWING = np.clip((_RAMP - 0.1) / 0.5, 0.0, 1.0)  # past magenta quickly: the flood reads coral
_TURN = 0.5 * (_SWING + _SWING * _SWING * (3.0 - 2.0 * _SWING))
_REST = (0.22 + 0.18 * _ss(0.05, 0.5, _RAMP)).astype(np.float32)  # resting drive at each warmth: a fifth to two fifths
_RISE = _ss(0.1, 0.6, _RAMP).astype(np.float32)  # how far a flood lifts the drive toward full


def _h01(tag: str, k: int) -> float:
    """Hash of a counter to [0, 1)."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _convergents() -> list[tuple[float, float, int, float]]:
    """For each convergent p_k/q_k that 1,000 digits of pi fix: (ln q_k, ln(1 / (q_k |q_k pi - p_k|)), a_(k+1), q_k / q_(k-1))."""
    scale = 10 ** (_DIGITS + 10)

    def atan_inv(n: int) -> int:  # arctan(1 / n) in fixed point, for Machin's formula
        total = term = scale // n
        k, sign = 1, -1
        while term:
            term //= n * n
            k += 2
            total += sign * (term // k)
            sign = -sign
        return total

    num, den = 16 * atan_inv(5) - 4 * atan_inv(239), scale
    q0, q1 = 1, 0
    out = []
    while True:
        a, rem = divmod(num, den)
        q0, q1 = q1, a * q1 + q0
        num, den = den, rem
        if not den or q1 * q1 > 10 ** (_DIGITS - 4):  # past here the digits no longer fix the partial quotients
            return out
        # |q pi - p| = 1 / (q (x + q'/q)), with x the tail of the continued fraction and q' the denominator before
        out.append((math.log(q1), math.log(num / den + q0 / q1), num // den, q1 / q0 if q0 else 0.0))


def _approximants() -> tuple[list[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """The fractions that try to hit pi, for each side (0 below, 1 above), sorted by depth, and the convergents alone.

    Depth is -ln|pi - p/q|. Closeness is q^2 |pi - p/q|, small for a good fraction.
    """
    conv = _convergents()
    lnq, y, a_next, rho = (np.array(col) for col in zip(*conv))
    depth, close = 2.0 * lnq + y, np.exp(-y)
    sides: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[], []]
    # Before the first convergent stand 4/1, 7/2, ... 19/6, the fractions (3j + 1) / j, all above pi.
    j = np.arange(1.0, a_next[0])
    gap = 1.0 / j - close[0]
    sides[1].append((-np.log(gap), j * j * gap, np.zeros(len(j))))
    for k in range(len(conv)):
        side = k % 2  # 3/1 lies below pi, 22/7 above, and so on in turn
        sides[side].append((depth[k : k + 1], close[k : k + 1], np.log(a_next[k : k + 1].astype(np.float64))))
        if k + 2 < len(conv):
            # Between this convergent and the next on its side stand (p_k + j p_(k+1)) / (q_k + j q_(k+1)).
            j = np.arange(1.0, a_next[k + 1])
            theta = math.exp(y[k] - y[k + 1]) / rho[k + 1]
            sides[side].append((depth[k] - np.log1p(-j * theta) + np.log1p(j * rho[k + 1]), close[k] * (1.0 - j * theta) * (1.0 + j * rho[k + 1]), np.zeros(len(j))))
    per_side = [dict(zip(("depth", "close", "great"), (np.concatenate(col) for col in zip(*parts)))) for parts in sides]
    return per_side, {"depth": depth, "close": close, "side": np.arange(len(conv)) % 2}


def _afterglow(table: np.ndarray, nepers: float) -> np.ndarray:
    """Each row as the running maximum of itself and its own past, fading by e every `nepers` of depth, round the pass."""
    keep = math.exp(-1.0 / (nepers * _RES_W))
    out = np.empty_like(table)
    glow = table[:, -1].copy()
    for _ in range(2):  # the second time round, the end of the pass has carried its glow into the start
        for i in range(table.shape[1]):
            glow = np.maximum(table[:, i], glow * keep)
            out[:, i] = glow
    return out


def _textures() -> dict[str, Any]:
    """Warmth and ticks along the approach, as tables over depth for each side."""
    per_side, conv = _approximants()
    n_w = int((float(conv["depth"][-1]) - 12.0) * _RES_W)
    n_t = n_w * (_RES_T // _RES_W)
    span = n_w / _RES_W  # nepers of depth in one pass, a whole number of samples of both tables
    grid_w = np.arange(n_w) / _RES_W
    # Each row ends with two samples that repeat its first two: a lookup at the very end of a pass stays in its row.
    warmth = np.zeros((2 * len(_ROWS) + 1, n_w + 2), dtype=np.float32)
    great_w = np.zeros((2 * len(_ROWS), n_w + 2), dtype=np.float32)  # the same, from the great fractions alone
    ticks = np.zeros((_MIPS, 2, n_t + 2), dtype=np.float32)
    eta = (_FOCUS / _ROWS)[:, None, None]  # height of a sampled point as a part of its distance from pi

    def allowed(close: np.ndarray) -> np.ndarray:
        """How warm a fraction may turn its circle: a flood for a great one, a swell within the cool family for most."""
        return np.clip((-np.log(close) - 0.3) / (math.log(_GREAT) - 0.3), 0.1, 1.0)

    # A convergent's Ford circle reaches both wings and far up and down the zoom. These levels can matter at each depth.
    lvl = np.clip(np.searchsorted(conv["depth"], grid_w - 12.0)[:, None] + np.arange(28), 0, len(conv["depth"]) - 1)
    r_conv = np.exp(np.clip(conv["depth"][lvl] - grid_w[:, None], -80.0, 80.0))  # distance of the sample over distance of the fraction
    # The star looks straight up from pi: the height above pi itself, at the zoom's own scale.
    s_star = _FOCUS * r_conv
    warmth[-1, :n_w] = ((allowed(conv["close"][lvl]) >= 1.0) * _ss(*_EDGE, np.log(s_star / (conv["close"][lvl] * (1.0 + s_star * s_star))))).max(axis=1)
    for side, frac in enumerate(per_side):
        # Height of each sampled point in the Ford circles of the fractions on show. The largest one counts.
        near = np.clip(np.searchsorted(frac["depth"], grid_w)[:, None] + np.arange(-3, 4), 0, len(frac["depth"]) - 1)
        r = np.concatenate([np.exp(np.minimum(frac["depth"][near] - grid_w[:, None], 80.0)), r_conv], axis=1)
        close = np.concatenate([frac["close"][near], conv["close"][lvl]], axis=1)
        same = np.concatenate([np.ones(near.shape), np.where(conv["side"][lvl] == side, 1.0, -1.0)], axis=1)
        height = np.log(eta * r / (close * (r * r * (1.0 + eta * eta) - 2.0 * same * r + 1.0)))
        # A point is as warm as the circle it lies in allows. The largest counts.
        # Deep inside a great circle, round its tick, the table runs past 1: there the flood pales toward white.
        deep = _HEART * (allowed(close) >= 1.0) * _ss(_EDGE[1] + 1.5, _EDGE[1] + 4.5, height)
        rows = slice(side * len(_ROWS), (side + 1) * len(_ROWS))
        warmth[rows, :n_w] = (allowed(close) * _ss(*_EDGE, height)).max(axis=2)
        great_w[rows, :n_w] = ((allowed(close) >= 1.0) * _ss(*_EDGE, height) + deep).max(axis=2)
        # Ticks. One that stands too near its neighbours for a given width is left out, so a crowd reads as a glow.
        gap = np.diff(frac["depth"])
        gap = np.minimum(np.append(gap, 9.0), np.insert(gap, 0, 9.0))
        bright = 0.3 + 0.4 * _ss(0.3, 1.8, -np.log(frac["close"]))
        great = _ss(1.6, 3.2, frac["great"])  # a convergent followed by a large partial quotient
        at = frac["depth"] * _RES_T
        for mip in range(_MIPS):
            sigma = _TICK_0 * 2.0 ** (0.5 * mip)
            for weight, wide in ((bright * _ss(3.0, 6.0, gap / sigma) * (1.0 - great), 1.0), (great, 1.8)):
                keep = np.flatnonzero((weight > 0.01) & (frac["depth"] < span))
                taps = np.arange(-int(4.0 * wide * sigma * _RES_T) - 1, int(4.0 * wide * sigma * _RES_T) + 2)
                idx = np.rint(at[keep]).astype(np.intp)[:, None] + taps
                val = weight[keep, None] * np.exp(-0.5 * np.square((idx - at[keep, None]) / (wide * sigma * _RES_T)))
                np.maximum.at(ticks[mip, side], idx % n_t, val.astype(np.float32))
    # Every LED runs through these tables at the zoom rate, so an edge narrower than a third of a second of zoom
    # would jump on the lights. Soften along depth.
    # A flood eases in and out more slowly still, so a region sweeps hot rather than pumping the venue.
    warmth[:-1, :n_w] = gaussian_filter1d(warmth[:-1, :n_w], _SOFT * _RES_W, axis=1, mode="wrap")
    warmth[-1:, :n_w] = gaussian_filter1d(warmth[-1:, :n_w], _EASE * _RES_W, axis=1, mode="wrap")
    great_w[:, :n_w] = gaussian_filter1d(great_w[:, :n_w], _EASE * _RES_W, axis=1, mode="wrap")
    # A flood glows on before its circle arrives and fades after it has passed, so it never leaves a region at once.
    great_w[:, :n_w] = _afterglow(_afterglow(great_w[:, :n_w], _FADE_OUT)[:, ::-1], _FADE_IN)[:, ::-1]
    # One pass ends where the digits run out. Its last two nepers lead back into its first sample.
    tail = np.linspace(0.0, 1.0, 2 * _RES_W, endpoint=False, dtype=np.float32)
    for table in (warmth, great_w):
        table[:, n_w - 2 * _RES_W : n_w] += (table[:, :1] - table[:, n_w - 2 * _RES_W : n_w]) * tail
        table[:, n_w:] = table[:, :2]
    ticks[:, :, n_t:] = ticks[:, :, :2]
    return {"span": span, "warmth": warmth.ravel(), "great": great_w.ravel(), "n_w": n_w, "ticks": ticks.ravel(), "n_t": n_t}


_TEX = _textures()


def _pieces(n: int, ctx: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piece number, position along the wire and wire number for every LED. Wires follow LED order inside each controller bus."""
    order = getattr(ctx, "led_indices", None)
    ids = getattr(ctx, "controller_ids", None)
    if order is None or ids is None or len(order) != n or len(ids) != n:
        order, ids = np.arange(n), ["" for _ in range(n)]
    order = np.asarray(order, dtype=np.int64)
    buses = getattr(ctx, "bus_lengths", None) or {}
    piece, along, wire = np.zeros(n, dtype=np.intp), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.intp)
    count = word = wires = 0
    for cid in dict.fromkeys(ids):
        mine = np.flatnonzero(np.array([c == cid for c in ids]))
        bus = np.searchsorted(np.cumsum(buses.get(cid) or [])[:-1], order[mine], side="right")
        for b in np.unique(bus):
            run = mine[bus == b]
            pos = order[run] - order[run].min()
            cuts, end = [0], 0
            while True:  # lengths in the order of the Fibonacci word, which never settles into a period
                end += _LONG if math.floor((word + 2) / _PHI) - math.floor((word + 1) / _PHI) else _SHORT
                word += 1
                if end + 55 > pos.max() + 1:  # a short remainder joins the last piece
                    break
                cuts.append(end)
            mine_piece = np.searchsorted(cuts, pos, side="right") - 1
            piece[run], along[run], wire[run] = count + mine_piece, pos - np.take(cuts, mine_piece), wires
            count += len(cuts)
            wires += 1
    return np.unique(piece, return_inverse=True)[1], along, wire  # pieces with no mapped LED drop out


def _build(pts: np.ndarray, ctx: Any, extras: dict[str, Any]) -> dict[str, Any]:
    n = len(pts)
    p64 = pts.astype(np.float64)
    piece, along, wire = _pieces(n, ctx)
    pieces = int(piece.max()) + 1
    measured = np.asarray(extras["measured"], dtype=bool) if len(extras["measured"]) == n else np.ones(n, bool)
    u = np.zeros(n)
    wing = np.zeros(n, dtype=np.intp)
    star_at = np.zeros((pieces, 3))
    ends = np.zeros((pieces, 3))  # reach of the two wings in LEDs, and the wire
    for w in range(pieces):
        led = np.flatnonzero(piece == w)
        reach = along[led].max() - along[led].min()
        section = along[led].min() + reach * (1.0 / _PHI if w % 2 else 1.0 - 1.0 / _PHI)
        # The star stands on a measured LED: pi is a place the map is sure of.
        star = led[np.argmin(np.abs(along[led] - section) + 1e3 * ~measured[led] * measured[led].any())]
        u[led] = along[led] - along[star]
        wing[led] = (u[led] > 0.0) ^ (w % 2 == 1)  # in turn, so the wings that meet between two stars are of one family
        star_at[w] = p64[star]
        ends[w] = -u[led].min() + 0.5, u[led].max() + 0.5, wire[led[0]]
    # Where two pieces meet on a wire they show one depth, so colour runs on across the join.
    join = np.zeros(pieces)
    for w in range(1, pieces):
        if ends[w, 2] == ends[w - 1, 2]:
            join[w] = join[w - 1] + math.log(ends[w, 0] / ends[w - 1, 1])
    # Neighbourhoods: pieces whose stars lie near each other share one depth. Seeds by farthest-point choice.
    seeds = [int(np.argmin(np.linalg.norm(star_at - star_at.mean(axis=0), axis=1)))]
    far = np.linalg.norm(star_at - star_at[seeds[0]], axis=1)
    for _ in range(max(1, round(pieces / _PATCH)) - 1):
        seeds.append(int(np.argmax(far)))
        far = np.minimum(far, np.linalg.norm(star_at - star_at[seeds[-1]], axis=1))
    patch = np.argmin(np.linalg.norm(star_at[:, None] - star_at[seeds][None], axis=2), axis=1)
    reach = np.maximum(np.abs(u), _STAR_GAP)
    mip = np.clip(np.rint(2.0 * np.log2(0.55 / reach / _TICK_0)), 0, _MIPS - 1).astype(np.intp)  # a tick is never thinner than an LED
    row_at = np.clip(np.log(reach / _ROWS[0]) / math.log(_ROWS[1] / _ROWS[0]), 0.0, len(_ROWS) - 1.001)
    row = row_at.astype(np.intp)
    # Dense clusters are damped so they do not outshine the open strands.
    tree = cKDTree(p64)
    near = tree.query(p64, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    counts = np.asarray(tree.query_ball_point(p64, 6.0 * pitch, return_length=True), dtype=np.float64)
    crowd = max(1.0, float(np.median(counts)))
    return {
        "ref": None,
        "piece": piece,
        "ln_u": np.log(reach),
        "row_w": (wing * len(_ROWS) + row) * (_TEX["n_w"] + 2),
        "row_mix": (row_at - row).astype(np.float32),
        "wing_t": (mip * 2 + wing) * (_TEX["n_t"] + 2),
        "lut_row": (patch[piece] * 2 + wing) * 256,
        "mood": 2.0 * math.pi * np.mod(np.arange(len(seeds)) / _PHI, 1.0),
        "star": np.exp(-np.square(u / 1.4)).astype(np.float32),  # three white LEDs
        "corona": np.exp(-np.square(u / 2.8)).astype(np.float32),
        # Each neighbourhood starts at its own depth and zooms at its own rate, a golden-ratio step from the last.
        "start": np.array([_h01("depth", k) for k in range(len(seeds))])[patch] * _TEX["span"] + join,
        "rate": (_ZOOM * (1.0 + 0.12 * (np.mod(np.arange(len(seeds)) / _PHI, 1.0) - 0.5)))[patch],
        "gain255": (np.clip(np.sqrt(2.0 * crowd / np.maximum(counts, 1.0)), 0.35, 1.0) * 255.0).astype(np.float32)[:, None],
    }


def _geometry(xyz: np.ndarray, ctx: Any, extras: dict[str, Any]) -> dict[str, Any]:
    geo = _GEO.get("geo")
    order = getattr(ctx, "led_indices", None)
    if geo is None or geo["ref"] is not xyz or geo["order"] is not order or geo["token"] != extras["token"]:
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        digest = hashlib.blake2b(pts.tobytes(), digest_size=8)
        digest.update(np.ascontiguousarray(order if order is not None else []).tobytes())
        digest.update(repr((list(getattr(ctx, "controller_ids", None) or []), getattr(ctx, "bus_lengths", None))).encode())
        key = (digest.digest(), extras["token"])
        if geo is None or geo["key"] != key:
            geo = _GEO["geo"] = dict(_build(pts, ctx, extras), key=key, token=extras["token"])
        geo["ref"], geo["order"] = xyz, order
    return geo


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Approach onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    flood = min(1.0, float(np.clip(params.get("flood", DEFAULTS["flood"]), 0.0, 1.5)) / DEFAULTS["flood"])
    tick_amt = float(np.clip(params.get("ticks", DEFAULTS["ticks"]), 0.0, 1.5))
    star_amt = float(np.clip(params.get("stars", DEFAULTS["stars"]), 0.0, 1.5))

    tt = _EXTRAS.show_time(float(t)) * float(np.clip(params.get("speed", DEFAULTS["speed"]), 0.0, 4.0))
    geo = _geometry(xyz, ctx, _EXTRAS.scene_extras(ctx))
    piece = geo["piece"]

    # ── Depth of every piece, reduced in float64: months of uptime lose no precision ──
    span = _TEX["span"]
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    # A fixed step in log depth pushes distant rings farther than those beside each star.
    depth = np.mod(np.mod(geo["rate"] * tt, span) + geo["start"] + 0.155 * beat + 0.24 * swell, span)
    offset = depth.take(piece) - geo["ln_u"]
    if beat or wake:
        # A push starts at the star, then rolls through successive scales of the zoom.
        offset += 0.12 * (wake - beat) * np.clip(geo["ln_u"] / 4.0, 0.0, 1.0)
    at = np.mod(offset, span)

    # ── Warmth: how deep each LED sits in the Ford circle of a fraction on show ──
    tex_w, stride = _TEX["warmth"], _TEX["n_w"] + 2
    x = at * _RES_W
    i0 = x.astype(np.intp)
    f = (x - i0).astype(np.float32)
    i0 += geo["row_w"]

    def lookup(tex: np.ndarray) -> np.ndarray:
        inner = tex.take(i0)
        inner += (tex.take(i0 + 1) - inner) * f
        outer = tex.take(i0 + stride)
        outer += (tex.take(i0 + stride + 1) - outer) * f
        return inner + (outer - inner) * geo["row_mix"]

    warm = np.minimum(lookup(tex_w), np.float32(1.0))  # any circle: the resting swell
    great = lookup(_TEX["great"]) * np.float32(flood)  # a great circle only: the flood, eased
    hot = np.minimum(great, np.float32(1.0))
    heart = np.maximum(great - np.float32(1.0), np.float32(0.0))[:, None] * np.float32(0.85 / _HEART)
    # The star looks straight at pi. It glows hot while the zoom is inside the circle of a great fraction.
    x = depth * _RES_W
    i0 = x.astype(np.intp)
    at_star = tex_w[2 * len(_ROWS) * stride + i0] * (1.0 - (x - i0)) + tex_w[2 * len(_ROWS) * stride + i0 + 1] * (x - i0)
    at_star = (np.clip((at_star - _STAR_AT) / (1.0 - _STAR_AT), 0.0, 1.0) * flood).astype(np.float32).take(piece)[:, None]

    # ── Colour: each wing turns from its own cool hue through rose to the flood colour, one way round the wheel ──
    # Each neighbourhood drifts inside its two families on two periods in golden ratio, so no mood comes back.
    turn = 2.0 * math.pi * math.fmod(tt / 233.0, 1.0)
    slow = 2.0 * math.pi * math.fmod(tt / (233.0 * _PHI), 1.0)
    below = _BELOW + 8.0 * math.sin(turn) + 5.0 * math.sin(slow) + 5.0 * np.sin(slow + geo["mood"])
    above = _ABOVE + 6.0 * math.sin(slow + 2.0) + 8.0 * np.sin(turn + geo["mood"])
    base = np.stack([below, above], axis=1)[:, :, None]
    arc = np.interp(base, _HUE_AT, _ARC)
    arc = arc + (_ARC_FLOOD - arc) * _TURN
    lut = _WHEEL_AT.take((arc.ravel() * (1.0 / _ARC_STEP)).astype(np.intp), axis=0)
    hot_i = (hot * np.float32(255.0)).astype(np.intp)
    full = lut.take(geo["lut_row"] + hot_i, axis=0)  # the colour at full drive
    rest = _REST.take((warm * np.float32(255.0)).astype(np.intp))
    rgb = full * (rest + (np.float32(1.0) - rest) * _RISE.take(hot_i))[:, None]
    rgb += (_HOT - rgb) * heart  # the heart of a great circle pales toward white

    # ── Ticks: the fractions themselves, full-drive beads of their wing's hue, each at the width its LED can show ──
    if tick_amt > 0.01:
        x = at * _RES_T
        i0 = x.astype(np.intp)
        f = (x - i0).astype(np.float32)
        i0 += geo["wing_t"]
        tick = _TEX["ticks"].take(i0)
        tick += (_TEX["ticks"].take(i0 + 1) - tick) * f
        rgb += (full - rgb) * (tick * np.float32(min(1.0, tick_amt)))[:, None]

    # ── The star: white, with a wider hot corona while a great fraction seems to sit on it ──
    if star_amt > 0.01:
        _, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
        corona = at_star + (1.0 - at_star) * np.float32(0.09 * mid + 0.55 * treble)
        glow = geo["star"][:, None] + (geo["corona"][:, None] - geo["star"][:, None]) * corona
        rgb += (_WHITE + (_HOT - _WHITE) * at_star - rgb) * (glow * np.float32(min(1.0, 1.25 * star_amt)))

    # ── Dense-cluster damping and a clean dark floor ──
    out = np.minimum(rgb * geo["gain255"], np.float32(255.0))
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))  # never rest inside the dither band
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
