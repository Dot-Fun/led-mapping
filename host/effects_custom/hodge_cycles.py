"""Four Shadows, One Body: four shafts of colour that always find the solid they are the shadows of.

Source: github.com/openai/math, family 032, "The rational Hodge conjecture for CM abelian varieties"
(2026-10-06, with a Lean formalization), read as raw research data that nobody outside OpenAI has checked.

What the result unlocks. Since Deligne (1982) one could list, on any abelian variety with complex
multiplication, every cohomology class that passes every known test for being the shadow of an algebraic
shape. Beyond divisors and a few low dimensions nobody could produce the shape. The paper claims the
shape always exists. If that holds, theorems of Milne give the Tate conjecture for abelian varieties over
finite fields and the Hodge standard conjecture, and with family 001 one cycle casts the right shadow in
every cohomology theory at once. The unlock stays inside mathematics. It builds no cipher and breaks none.

What each part of the picture is:

  * A shaft is one degree-one class: an embedding line of H^1, holomorphic or antiholomorphic. The proof
    reduces everything to four of them on one surface, v1 + v2 = v3 + v4, two of each kind.
  * The four shafts of a quadruple all lean 60 degrees from upright, and round the vertical they stand a
    golden angle apart. None is level or vertical, no two lie over each other from any side, and the frame
    of four turns slowly, so the eye reads depth from it wherever a person stands.
  * Before: the shafts slide on their own paths. Two or three cross. All four never do, and there is no
    body anywhere. These are shadows with no body. Beads of light already run along each shaft, so its
    lean shows as light that steps from strand to strand.
  * The unlock: the four axes are drawn to one point, and the body swells out of nothing where an LED lies
    deep inside all four shafts at once. This is the proof's own test: the cup product of the four classes
    over the surface is not zero, so the surface gives the cycle.
  * The body is a jewel lit from four sides. Each shaft lights the face that it enters in its own hue at
    full drive, the seams between faces are white, and the core is white and small.
  * After: the body travels through the venue and carries its four shafts, and the beads that run out
    along them from the body grow deeper. Each shaft runs on to the ground and lands there as a pool of its colour. On a
    wire that runs level (a ground outline, a stair rail) the pool spreads along the wire. Four pools, four
    shafts, one body.
  * Then the hues turn, the shafts part, and the quadruple seeks a new place. Every search ends in a body.
  * Three quadruples live at once, each in its own part of the venue, with lives out of step. So somewhere
    a body is always forming, and no part of the venue waits on a dim ground.

Colour. A rectangle tetrad in OKLab: hues h, h + 63.4, h + 180, h + 243.4, the corners of a golden
rectangle drawn in the hue circle. Conjugation is the half turn of hue, so the relation v1 + v2 = v3 + v4
is the fact that the four hue vectors sum to zero, and the core of the body is white for that reason.
Shafts do not add: an LED takes the shaft it lies deepest in, and a thin crease of the ground colour
parts two shafts, as lead parts the panes of a window. So every colour stays saturated. Round its bright
core each shaft throws a wide dim glow in its own hue. A dim yellow is olive, so the glow of a yellow or
lime shaft goes to amber. Far from every shaft the ground holds a deep blue to violet: it leans toward
the widest gap of the tetrad but stays within about 45 degrees of the middle of the cool half of the
circle. The palette changes only by rotation: h steps by the golden angle for each new search. All
values are linear light (the controllers run with gamma off).

Brightness. The crests, the faces and the white core stay at full drive. The glow and the ground rise or
fall together so that the mean drive of the venue stays the same, and shafts that cross few LEDs grow
fatter. Where LEDs crowd together the output is damped and the body shows no white, which would glare.

The golden ratio. The tetrad is a golden rectangle. The hue steps by the golden angle, and the four
shafts stand a golden angle apart. The places where bodies form are visited in golden-ratio order, so
each lies far from the one before. All periods (the turn of the frame, the wander of each shaft, the
drift of the body, the beads, the length of a search) stand in powers of phi, so they never line up again.

Nothing loops. Time is the wall clock (`LEDMAP_T0` pins it), and every phase is reduced in float64.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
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

NAME = "Four Shadows, One Body"
DESCRIPTION = (
    "Four leaning shafts of colour drift through the venue and slide toward each other. Each time all four "
    "meet, a jewel with a white core lights at the crossing and carries the shafts with it, while each shaft "
    "lands on the ground as a pool of its colour. Built from the proof of the Hodge conjecture for CM abelian varieties: "
    "every set of shadows that fits has a body. It never repeats."
)
DEFAULTS = {
    "girth": 0.5,
    "jewel": 0.6,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_GOLDEN_DEG = 360.0 / _PHI**2
_RECT_DEG = math.degrees(2.0 * math.atan(1.0 / _PHI))  # 63.4: the short side of a golden rectangle in the hue circle
# Caches live here, not in ctx.state: Studio clears ctx.state each time a controller drops or returns.
_LIVE: dict[str, Any] = {}

_SLOT_S = 89.0  # mean length of one quadruple's life, from its search to its release
_SEARCH = (0.28, 0.40)  # share of that life spent searching
_MEET_S = 8.0 * _PHI  # the four axes close on one point over this long
_PART_S = 8.0  # and part again over this long
_TURN_S = 34.0 * _PHI  # one turn of the frame about the vertical
_QUADS = 3  # each keeps to its own part of the venue, and their lives are out of step: some search while others are bound
_ROAM = 0.5  # a quadruple's places lie this near the heart of its part, in the same units as the girth
_SITES = 5  # places where a body can form, for each quadruple
_GIRTH = 0.15  # shaft radius, in units of the venue's median distance from its centre
_FILL = 0.20  # share of the LEDs that the shafts aim to hold
_LEVEL = 0.235  # mean drive that the venue holds, of full
_LEVEL_SPAN = (0.7, 1.45)  # how far the embers, haze and ground may move to hold it
_WANDER = 0.30  # how far a free shaft strays from the meeting place, same units
_DRIFT = 0.12  # how far a body travels round its place
_REACH = (1.0, 1.7)  # a shaft is whole this far along from its meeting place, and gone by this far, same units
_BODY = 0.30  # half-width of the body, same units
_CORE = (0.25, 0.42)  # the body is white where an LED lies this deep in it (full, none), as a share of that half-width
_CREASE = 0.2  # half width of the crease between two shafts, in shaft radii
_BEAD = (0.4, 0.8)  # how much the neck between two beads thins a shaft (free, bound): beads that run show its lean
_BEAD_LEN = 2.4  # from one bead to the next, in shaft radii
_BEAD_S = _PHI**2  # seconds from one bead to the next
_SPREAD = 0.09  # a pool runs along a level wire: this much shaft radius is lost for each LED of wire
_SHY = 14.0  # a pool starts to thin this many LEDs before the end of its wire
_GROUND = 0.24  # the ground far from every shaft
_EMBER = 0.42  # the rim of a shaft
_GLOW = 0.30  # and the outer part of the glow round it
_GROUND_HUE = 265.0  # the middle of the cool half of the hue circle
_COOL = 45.0  # the ground stays within about this many degrees of that middle, so it never turns rose or green
_SWING = 18.0  # the ground changes gap while the two gaps are within this many degrees of equally near
_IVORY = np.array([1.0, 0.93, 0.80])

# Across a shaft, 0 at its axis and 1 at its radius: a core at full drive, a rim that sinks to an ember,
# and a glow beyond the radius that hands over to the ground.
_LUT_N = 256
_LUT_SPAN = 5.0
_x = np.linspace(0.0, _LUT_SPAN, _LUT_N)


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


_TO_EMBER = _ss(0.72, 1.0, _x)[:, None]  # crest to ember
_TO_GLOW = _ss(1.0, 1.8, _x)[:, None]  # the ember sinks to a glow
_FAR = _ss(1.8, 4.0, _x)[:, None]  # and the glow gives way to the ground
_SPARE = np.tile(_ss(0.55, 0.9, _x), 4)  # 0 on a crest, 1 from the ember outward

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB: the most saturated light at each hue.

    Hues lighter than `lightness` are driven lower, so yellow and cyan do not outshine red and blue.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.86)
# Hue of a colour when it is dim. Yellow and lime go to amber, because a dim yellow is olive.
_EMBER_X = [0.0, 40.0, 65.0, 110.0, 150.0, 245.0, 300.0, 335.0, 360.0]
_EMBER_Y = [-8.0, 28.0, 42.0, 52.0, 175.0, 270.0, 280.0, 310.0, 352.0]


def _at_hue(deg: Any) -> np.ndarray:
    """Colour of a hue angle (scalar or array), interpolated between table entries."""
    u = np.asarray(deg, dtype=np.float64) % 360.0 * 2.0
    i = np.floor(u).astype(np.intp)
    f = (u - i)[..., None]
    return _VIVID[i % 720] * (1.0 - f) + _VIVID[(i + 1) % 720] * f


def _ember_hue(deg: Any) -> Any:
    return np.interp(np.asarray(deg, dtype=np.float64) % 360.0, _EMBER_X, _EMBER_Y)


def _h01(tag: str, k: int) -> float:
    """Hash of a slot counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _turn(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Phase in radians of a slow cycle, reduced in float64 so months of uptime lose no precision."""
    return 2.0 * math.pi * math.fmod(tt / period_s + offset, 1.0)


def _slot_start(k: int, q: int) -> float:
    return _SLOT_S * (k + 0.3 * _h01(f"start{q}", k) + q / _PHI)


def _score(tt: float, q: int, sites: int) -> tuple[float, int, int, float, int]:
    """Where quadruple q stands at tt: how bound its four shafts are (0 free, 1 met), the place its last
    body left, the place this one forms, how far the search has moved between them, and its number."""
    k = math.floor(tt / _SLOT_S - q / _PHI)
    if tt < _slot_start(k, q):
        k -= 1
    t0, t1 = _slot_start(k, q), _slot_start(k + 1, q)
    search = (t1 - t0) * (_SEARCH[0] + (_SEARCH[1] - _SEARCH[0]) * _h01(f"search{q}", k))
    bound = float(_ss(search, search + _MEET_S, tt - t0) * (1.0 - _ss(t1 - _PART_S, t1, tt)))
    place = [int(math.fmod(j / _PHI, 1.0) * sites) for j in (k - 1, k)]
    return bound, place[0], place[1], float(_ss(0.0, search, tt - t0)), k


def _wires(pts: np.ndarray, pitch: float, ctx: Any) -> dict[str, np.ndarray] | None:
    """The LEDs on wires that run level, in wire order, with the cost of running along the wire to each."""
    n = len(pts)
    led = getattr(ctx, "led_indices", None)
    cids = getattr(ctx, "controller_ids", None)
    if led is None or cids is None or len(led) != n or len(cids) != n or n < 3:
        return None
    _, cnum = np.unique(np.asarray(cids), return_inverse=True)
    order = np.lexsort((np.asarray(led), cnum))
    p = pts[order]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cut = np.concatenate([[False], (np.diff(cnum[order]) != 0) | (step > 4.0 * pitch)])
    rise = np.concatenate([[1.0], np.abs(np.diff(p[:, 1])) / np.maximum(step, 1e-9)])
    rise[cut] = 1.0
    rise = np.convolve(rise, np.ones(9) / 9.0, mode="same")
    level = rise < 0.45  # a wire that climbs gives a pool nothing to run along
    if not level.any():
        return None
    cut = (cut | ~level)[level] | np.concatenate([[False], np.diff(np.flatnonzero(level)) > 1])
    # The wall makes every new stretch of wire start afresh: nothing runs across a cut.
    stretch = np.cumsum(cut)
    along = _SPREAD * np.arange(len(cut)) + 1e4 * stretch
    # A pool thins out toward the end of its stretch of wire, so it never stops at a hard edge where two wires meet.
    start = np.flatnonzero(np.concatenate([[True], cut[1:]]))
    size = np.diff(np.concatenate([start, [len(cut)]]))
    place = np.arange(len(cut)) - start[stretch - stretch[0]]
    edge = np.minimum(place, size[stretch - stretch[0]] - 1 - place)
    shy = _LUT_SPAN * np.maximum(0.0, 1.0 - edge / _SHY)
    return {"leds": order[level], "along": along[None, :], "shy": shy[None, :]}


def _run_along(delta: np.ndarray, wire: dict[str, np.ndarray]) -> None:
    """A pool runs along a level wire: depth in a shaft becomes the least of depth plus wire cost, both ways."""
    d = delta[:, wire["leds"]].astype(np.float64)
    fwd = np.minimum.accumulate(d - wire["along"], axis=1) + wire["along"]
    bwd = np.minimum.accumulate((d + wire["along"])[:, ::-1], axis=1)[:, ::-1] - wire["along"]
    delta[:, wire["leds"]] = np.minimum(d, np.minimum(fwd, bwd) + wire["shy"])


def _build_topology(xyz: np.ndarray, key: bytes, ctx: Any) -> dict[str, Any]:
    raw = np.ascontiguousarray(xyz, dtype=np.float64)
    n = len(raw)
    centre = np.median(raw, axis=0)
    pts = raw - centre
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    scale = max(float(np.median(np.linalg.norm(pts, axis=1))), 4.0 * pitch, 1e-6)

    # Places where a body can form: points with wire all round them, so the body and its shafts show.
    # Fullness counts occupied cells of space, not LEDs, or one tight coil would outweigh a whole canopy.
    cells = np.unique(np.floor(pts / (4.0 * pitch)), axis=0) * (4.0 * pitch)
    full = np.asarray(cKDTree(cells).query_ball_point(pts, 0.45 * scale, return_length=True))
    # Equal counts are ranked by position, never by LED number, so the picture does not depend on LED order.
    full = full + 0.5 * np.modf(np.abs(np.sin(pts @ np.array([127.1, 311.7, 74.7]) / scale) * 43758.5453))[0]
    # Each quadruple has a part of the venue to itself, so its four shafts read as one figure. The parts are
    # spread through occupied space, not through LEDs: the fullest place first, then the place farthest from
    # every part so far. Inside its part a quadruple has a few places, spread the same way.
    ok = np.flatnonzero(full >= np.percentile(full, 8))

    def spread(among: np.ndarray, count: int) -> list[int]:
        pick = [int(among[np.argmax(full[among])])]
        gap = np.linalg.norm(pts[among] - pts[pick[0]], axis=1)
        while len(pick) < min(count, len(among)):
            pick.append(int(among[np.argmax(gap)]))
            gap = np.minimum(gap, np.linalg.norm(pts[among] - pts[pick[-1]], axis=1))
        return pick

    hearts = spread(ok, _QUADS)
    part = np.argmin(np.linalg.norm(pts[ok][:, None, :] - pts[hearts][None, :, :], axis=2), axis=1)
    # The heart of a part is then moved to the middle of the part, so a figure fills it.
    hearts = [int(ok[part == q][np.argmin(np.linalg.norm(pts[ok[part == q]] - pts[ok[part == q]].mean(axis=0), axis=1))]) if np.any(part == q) else h for q, h in enumerate(hearts)]
    sites = []
    for q in range(_QUADS):
        mine = ok[part == q % len(hearts)]
        mine = mine[np.linalg.norm(pts[mine] - pts[hearts[q % len(hearts)]], axis=1) <= _ROAM * scale]
        if not len(mine):  # LEDs that share one position give parts with nothing in them
            mine = np.array([hearts[q % len(hearts)]])
        sites.append(np.stack([pts[tree.query_ball_point(pts[i], 0.3 * scale)].mean(axis=0) for i in spread(mine, _SITES)]))

    counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    return {
        "key": key, "ref": None, "pts": np.ascontiguousarray(pts.T, dtype=np.float32), "p2": np.sum(pts * pts, axis=1).astype(np.float32),
        "scale": scale, "sites": sites, "wire": _wires(pts, pitch, ctx),
        "gain255": (np.clip(excess**-0.6, 0.4, 1.0) * np.float32(255.0))[:, None], "rows": np.arange(4 * _QUADS)[:, None],
        "share": np.clip(excess**-0.6, 0.4, 1.0).astype(np.float64).ravel() / len(pts),
        "sparse": np.square(np.clip((excess**-0.6 - 0.4) / 0.6, 0.0, 1.0)).astype(np.float32),
    }  # fmt: skip


_LEAN = math.radians(60.0)  # every shaft leans this far from upright, so it runs a long way through a low venue


def _axes(tt: float, topo: dict[str, Any], twist: float = 0.0) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    """Direction of every shaft and a point on it, how bound each quadruple is, and the hue h of the tetrad."""
    scale = topo["scale"]
    axes, through, bound = [], [], []
    hue = 0.0
    for q in range(_QUADS):
        sites = topo["sites"][q]
        met, was, now, sought, k = _score(tt, q, len(sites))
        place = sites[was] + (sites[now] - sites[was]) * sought
        place = place + _DRIFT * scale * np.array([math.sin(_turn(tt, 55.0, 0.4 * q)), 0.5 * math.sin(_turn(tt, 55.0 * _PHI, 0.3 + 0.4 * q)), math.sin(_turn(tt, 55.0 / _PHI, 0.6 + 0.4 * q))])
        # The frame of four turns about the vertical. The second quadruple turns the other way, more slowly.
        # Round the vertical the four stand a golden angle apart, as leaves do round a stem: no two lie over each other
        # from any side, and from above they make an eight-armed star.
        az = (1.0 - 2.0 * (q % 2)) * (_turn(tt, _TURN_S * _PHI**q) + twist) + np.arange(4) * math.radians(_GOLDEN_DEG)
        axes.append(np.stack([math.sin(_LEAN) * np.cos(az), np.full(4, math.cos(_LEAN)), math.sin(_LEAN) * np.sin(az)], axis=1))
        stray = np.array([[math.sin(_turn(tt, 34.0 * _PHI ** (0.37 * i + 0.61 * j + 0.23 * q), 0.137 * (3 * i + j + 5 * q) + 0.05)) for j in range(3)] for i in range(4)])
        through.append(place + (1.0 - met) * _WANDER * scale * stray * (1.0, 0.4, 1.0))  # venues are low: stray less in height
        bound.append(met)
        if q == 0:  # the palette belongs to the first quadruple: it turns by a golden angle during each of its searches
            hue = math.fmod((k - 1) * _GOLDEN_DEG, 360.0) + _GOLDEN_DEG * sought
    return np.concatenate(axes), np.concatenate(through), bound, hue


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Four Shadows, One Body onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)
    girth = float(np.clip(params.get("girth", DEFAULTS["girth"]), 0.0, 1.5))
    jewel = float(np.clip(params.get("jewel", DEFAULTS["jewel"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t))

    topo = _LIVE.get("topo")
    if topo is None or topo["ref"] is not xyz:  # the engine passes one array per scene, so hashing every frame is waste
        led = getattr(ctx, "led_indices", None)
        digest = hashlib.blake2b(np.ascontiguousarray(xyz, dtype=np.float32).tobytes(), digest_size=8)
        if led is not None and len(led) == n:
            digest.update(np.ascontiguousarray(led, dtype=np.int64).tobytes())
            digest.update("|".join(map(str, getattr(ctx, "controller_ids", None) or ())).encode())
        key = digest.digest()
        if topo is None or topo["key"] != key:
            topo = _LIVE["topo"] = _build_topology(xyz, key, ctx)
        topo["ref"] = xyz

    # ── Depth of every LED in every shaft, in shaft radii: 0 on the axis, 1 at the radius ──────────
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, tide, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    axes, through, bound, hue = _axes(tt, topo, 0.08 * swell + 0.04 * tide)
    radius = _GIRTH * topo["scale"] * (0.7 + 0.6 * girth)
    pts = topo["pts"]  # one row for each coordinate, so every step below runs along whole rows
    along = axes.astype(np.float32) @ pts - np.sum(through * axes, axis=1).astype(np.float32)[:, None]
    d2 = topo["p2"] - 2.0 * (through.astype(np.float32) @ pts) + np.sum(through * through, axis=1).astype(np.float32)[:, None] - along * along
    delta = np.sqrt(np.maximum(d2, 0.0)) * np.float32(1.0 / radius)  # one row for each shaft
    # A shaft tapers to a point `_REACH` from its meeting place. Its far end would sweep across LEDs too fast to stay smooth.
    far = np.abs(along)
    taper = np.clip((far - np.float32(_REACH[0] * topo["scale"])) * np.float32(1.0 / ((_REACH[1] - _REACH[0]) * topo["scale"])), 0.0, 1.0)
    delta += np.float32(_LUT_SPAN + 1.0) * taper * taper
    # Shafts that cross few LEDs grow fatter and shafts that cross many grow leaner, so the venue keeps its brightness.
    lit = float(_ss(1.15, 0.7, delta.min(axis=0)).mean())
    delta *= np.float32(np.clip(math.sqrt(max(lit, 0.02) / _FILL), 0.74, 1.25))
    # The body is judged on the true shafts, before any pool spreads: how deep an LED lies in all four of a quadruple.
    # It is as wide as `_BODY` whatever the girth of the shafts, and it grows from nothing as its quadruple binds.
    grown = radius / (_BODY * topo["scale"] * (0.4 + jewel))
    deepest = np.minimum.reduce([np.maximum.reduce(delta[4 * q : 4 * q + 4]) * np.float32(grown / max(bound[q], 1e-3)) for q in range(_QUADS)])
    # A bound shaft carries light out from its body: its bright core swells and thins in beads that run outward.
    bead = far * np.float32(1.0 / (_BEAD_LEN * radius)) - np.float32(math.fmod(tt / _BEAD_S, 1.0) + 0.16 * beat + 0.07 * treble)
    # Let the impulse travel from the binding point out to the tip of each shaft.
    bead -= far * np.float32(0.16 * (echo - beat) / (_REACH[1] * topo["scale"]))
    bead -= np.floor(bead) + np.float32(0.5)
    bead = 1.0 - 4.0 * bead * bead  # 1 at the neck of a bead, 0 between necks, and smooth where it wraps
    neck = _BEAD[0] + (_BEAD[1] - _BEAD[0]) * np.array(bound, dtype=np.float32)
    delta *= 1.0 + np.repeat(neck, 4)[:, None] * bead * bead
    if topo["wire"] is not None:
        _run_along(delta, topo["wire"])
    first = delta.argmin(axis=0)
    d1 = delta.min(axis=0)
    d2nd = np.where(topo["rows"] == first, np.float32(np.inf), delta).min(axis=0)

    # ── Colour: a golden-rectangle tetrad, the ground in its widest cool gap, white as the sum ─────
    hues = hue + np.array([0.0, _RECT_DEG, 180.0, 180.0 + _RECT_DEG])
    # The ground takes the middle of whichever wide gap of the tetrad lies in the cool half of the circle. When the
    # palette turns and the other gap comes nearer, the ground swings over to it through the cool side, never by a jump.
    off = (hue + 0.5 * (_RECT_DEG + 180.0) - _GROUND_HUE + 90.0) % 180.0 - 90.0
    ground_hue = _GROUND_HUE + _COOL * math.tanh(off / _COOL) * min(1.0, (90.0 - abs(off)) / _SWING)
    ground = _at_hue(ground_hue) * _GROUND
    crest, ember = _at_hue(hues)[:, None, :], _at_hue(_ember_hue(hues))[:, None, :] * _EMBER
    # Outside the radius the ember sinks to a wide glow in the shaft's own hue, and the glow gives way to the ground.
    # Glow and ground are mixed as light, not led round the hue circle: a path round the circle would have to
    # choose a side, and it would jump each time the choice changed.
    # Widen the light profile, leaving the beads and shaft crossings in place.
    bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    to_ember = _ss(0.72, 1.0 + 0.10 * bass, _x)[:, None] if bass else _TO_EMBER
    glow = ember * (1.0 - (1.0 - _GLOW * (1.0 + 0.12 * mid) / _EMBER) * _TO_GLOW[None])
    lut = (crest + to_ember[None] * (glow - crest)) * (1.0 - _FAR[None]) + ground[None, None, :] * _FAR[None]
    lut = lut.reshape(-1, 3)
    # Shaft i of each further quadruple takes the hue of shaft i + 1 of the one before, so equal hues do not run side by side.
    shade = (first + first // 4) % 4
    idx = shade * _LUT_N + np.minimum(d1 * np.float32((_LUT_N - 1) / _LUT_SPAN), np.float32(_LUT_N - 1)).astype(np.intp)
    # The venue holds one mean brightness. The crests stay at full drive, and the embers, the haze and the ground
    # between them rise or fall to make up the rest. The mean is linear in that one gain, so one step solves it.
    share = np.bincount(idx, weights=topo["share"], minlength=4 * _LUT_N)
    level = lut.mean(axis=1)
    gain = 1.0 + (_LEVEL - share @ level) / max(share @ (level * _SPARE), 1e-6)
    lut *= (1.0 + (float(np.clip(gain, *_LEVEL_SPAN)) - 1.0) * _SPARE)[:, None]
    rgb = lut.astype(np.float32).take(idx, axis=0)
    # A crease of ground colour parts two shafts where an LED lies as deep in one as in the other. It widens with
    # depth, because far from both axes an LED changes sides fast. It takes the very colour that the far glow ends
    # in, so where both glows have given way to the ground the crease changes nothing.
    crease = np.exp(-np.square((d2nd - d1) / (np.float32(_CREASE) * (1.0 + d1))))[:, None]
    rgb += crease * (lut[_LUT_N - 1].astype(np.float32) - rgb)
    # The body: white where an LED lies deep in all four. It is laid over at full drive or not at all.
    if jewel > 0.01:
        # Each shaft lights the part of the body that it enters, at full drive, so the body is a jewel lit from four sides.
        # Where two of them light it alike, the seam between them is white, as the edge between two faces of a cut stone.
        pair = _at_hue(hues).sum(axis=0)
        white = (0.5 * pair / pair.max() + 0.5 * _IVORY).astype(np.float32)
        face = _at_hue(hues).astype(np.float32).take(shade, axis=0)
        # Where LEDs crowd together a white seam would glare, so there the seam is the dark crease, as lead in a window.
        dark = lut[_LUT_N - 1].astype(np.float32)
        face += crease * (dark + topo["sparse"][:, None] * (white - dark) - face)
        rgb += _ss(1.0, 0.85, deepest)[:, None] * (face - rgb)
        # Where LEDs crowd together a white core would read as glare, so there the body keeps its faces only.
        rgb += (_ss(_CORE[1], _CORE[0], deepest) * topo["sparse"])[:, None] * (white - rgb)

    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
