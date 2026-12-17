"""The Sealed Fall: light falls into a rotating black hole from two ends, and its future ends at the heart.

Source: github.com/openai/math, family 264, "Strong cosmic censorship near two-ended Kerr data"
(manuscript "Generic Future Inextendibility with Square-Integrable Connection Near a Fixed Kerr
Spacetime", 2026-09-23, machine-written and not yet checked by anyone outside its author, read as raw
research data).

What the result unlocks. In Kerr's exact rotating black hole, Einstein's equations stop deciding the
future at an inner surface, the Cauchy horizon: past it, many futures fit one past. It was open whether
a disturbed hole can still be continued as a solution in any sense. The paper claims that for almost
every vacuum disturbance near two-ended Kerr (a dense G-delta set, no symmetry assumed) no continuation
exists whose connection is even locally square-integrable. If it holds, general relativity stays
deterministic at such holes: one past, one future, and that future ends at a wall. The claim is local
to a neighbourhood of Kerr and it says nothing about holes far from Kerr.

What each part of the picture is:

  * The two ends. The data of the theorem have two ends, two outside universes joined by a bridge. Here
    they are the two outlying places of the venue that lie farthest apart, found from the map. A pulse
    runs in from the end through everything that lies in its direction, and where it reaches the venue's
    main mass it becomes a ball of light.
  * The fall. The ball is a wave packet from outside. It circles the heart of the venue, and each lap is
    shorter and closer in by the square root of the golden ratio, so two laps make one golden ratio and
    the ball keeps one speed. The lap count would have no bound in a finite time: the blueshift, in which
    the whole later history of the outside arrives in a finite time. The mode draws the first six laps.
    The plane of the path tilts more with each lap and its high point moves on by the golden angle (the
    hole rotates, and the proof needs that rotation), so the laps go over and under the heart as well as
    round it. Each fall circles an axis of its own: the thin axis of the venue's main mass, leant up to
    34 degrees to one side, in one sense or the other. So no two falls draw the same spiral. The ball
    and its wake draw in as the loops do.
  * Hue and brightness. Hue advances with the compression, from ember at launch to ice blue at the
    heart: the blueshift, as colour. Brightness grows as the fourth root of the compression, which is
    the amplitude exp(-kappa T / 4) of the proof's packet against a lapse of exp(-kappa T).
  * The wake. Every LED the ball passes lights at the ball's full drive just behind it and fades over about half a
    lap to a tint on the ground, so the fresh spiral is the comet's tail. The wake is a ribbon, narrower than the ball, so the spiral stays a line that
    cuts across the strands, with the floor between its turns. A place outside the main mass is lit by
    its direction alone and late by its distance, once for each lap and each time fainter by the golden
    ratio: the outside hears of each lap, and hears the fall fade.
  * The outside watches. Each outlying fixture (the tree, the tent, the art space, the stairs) shows a
    small image of the ball that circles the fixture's own middle once for each lap, and so quicker as
    the laps shorten. A thin fixture sees that circle edge on, as a runner that goes and comes back.
    The outside sees the fall redshifted: the farther the fixture, the more its hues hold back toward
    the launch hue.
  * The rival futures. When the ball reaches the heart, ghosts creep out of it along single wires, each
    in a different pale hue of the palette. They are the many continuations that an extendible black
    hole would allow.
  * The spark. A small pale spark has followed the ball down the same spiral since launch. It is the
    proof's device: one arbitrarily small, late wave packet, which the blueshift makes large enough at
    the heart to rule out every continuation. It arrives, a white ball about 0.4 units across flashes at
    the heart for about a second, the ghosts go out under it, and the heart is shut. How far the ghosts get before it
    arrives differs from fall to fall.

The order of ghosts first and spark second is the order of the proof's argument (take an extendible
case, then add a packet), played as a sequence. It is not an order in physical time. Laying the ends,
the orbit and the heart out in the venue is this mode's choice and not the paper's.

Nothing in the picture refers to a viewpoint or to height. The heart, the ends, the axis, the size of
the first lap and the ghost wires all come from the map, so the mode runs on any point cloud.

Colour, in OKLab and in linear light (the controllers run with gamma correction off):

  * The territory runs from ember to ice: one end launches in ember orange, the other in amber orange,
    and both walk the same arc down the wheel through red, rose, magenta and violet to ice blue at the
    heart. Warm is far and early, cold is near and late, so the arc is the fall. The path through
    magenta and violet and not through yellow and green keeps every step saturated.
  * The hue walks slowly on the wide first lap, so the launch reads orange, then faster, and is ice
    from the fourth lap on, so the inner laps leave an ice core round the heart.
  * The ground is steel blue at about a quarter of the ball's drive, so the ember comet stands on it
    by hue and by brightness, and a guest at any strand or fixture still sees it lit. The whole arc sways six
    degrees, so the palette changes by rotation and never by cross-fading.
  * Every hue is driven toward one OKLab lightness, so brightness carries only the fall. Blue and
    violet cannot reach it at full drive, so they take a little white up to a floor of lightness.
  * Every LED shows one hue: the mean place on the arc of all the light that reaches it, weighted by the
    fourth power of each level. Mixing the colours themselves would give a pale wash. The ball and the
    images on the outlying fixtures are the exception: they are laid over as light, because late in a
    fall the ball's ice is so far from its ember on the arc that a mean hue would jump at its edge.
  * Pale light is kept for the core of the ball, the spark, the ghosts and the ball that seals the
    heart. The seal is white with a trace of ice. The ghosts take hues round the whole wheel by golden
    angles, outside the ember-to-ice territory on purpose: every hue shows at the heart at once only
    while the future is undecided.

One fall at a time: each fall has a slot of 5 phi^5 seconds (about 55 s) to itself. It launches as the
last one seals, from the other end, and its lap time is set so that it seals just as its slot ends. So
the venue always holds exactly one comet, and the eye can follow it.

The golden ratio does the work in five places: the lap ratio (which makes the path a golden spiral and
keeps the ball's speed constant), the golden-angle steps of the ghost hues, the precession of the orbit's
high point, the fading of each lap as the outside sees it, and the ladder of periods 5 phi^n seconds.

Nothing loops. Time is the wall clock. Each fall takes its axis, sense, tilt, lap time,
ghost wires, ghost hues and ghost reach from a hash of its own unbounded number, so two evenings differ in what
falls where and not only in phase. `LEDMAP_T0` pins the clock.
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

NAME = "The Sealed Fall"
DESCRIPTION = (
    "A ball of light leaves one of the two far ends of the site and circles the heart in loops that tighten, quicken "
    "and change hue, leaving a spiral of colour on everything it passes. At the heart coloured ghosts start to creep "
    "out along single wires, until a small pale spark that has trailed the ball arrives and seals the heart shut."
)
DEFAULTS = {
    "speed": 1.0,
    "ghosts": 0.6,
    "wake": 0.6,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
# Geometry and finished falls are cached here, not in ctx.state: Studio clears ctx.state each time a controller drops.
_LIVE: dict[str, Any] = {}


def _period(n: int) -> float:
    """The ladder of periods, 5 phi^n seconds. Any two stand in an irrational ratio."""
    return 5.0 * _PHI**n


_SLOT = _period(5)  # each fall has a slot of 55.4 s to itself: one comet at a time
_Q = _PHI**-0.5  # each lap is shorter and closer in by this factor: two laps make one golden ratio
_LAPS = 6.0  # laps from launch to the heart
_WIRE_S = 0.6  # light that leaves or enters the main mass travels this many of its radii a second
_FAR_S = 12.0  # and is never later than this, so a finished fall has reached every place before its dye is kept
_DYE = 0.12  # level a wake keeps after its bright tail: under the ground, so it only tints the steel blue
_DYE_S = 0.75 * _SLOT  # a finished fall's dye fades over this long
_REST = 0.05  # how far a wake slides from the hue of the ball toward the hue of the ground
_FLOOR = 0.27  # the ground: steel blue at about a quarter of the ball's drive, so the ember comet stands on it
_BALL = 1.2  # width of the ball at launch, against the width that reaches the outlying places
_NARROW = 0.5  # the ball and its wake narrow by _Q to this power each lap
_HUE_EMBER = 58.0  # OKLab hue at launch from the far end: ember orange
_ORANGE = 14.0  # the other end launches this many degrees warmer: amber orange
# Places on the arc of hues, in degrees down the wheel from ember orange through red, rose, magenta and violet.
_ARC_WALL = 196.0  # ice blue (hue 222), reached at the heart
_ICE = 4.0  # the ball is ice blue from this lap on, so the inner laps leave an ice core
_ARC_REST = 163.0  # steel blue (hue 255), the hue of the ground
_RING = 1.2  # an outlying fixture's image of the ball circles at this many of its own spreads from its middle
_SPOT = 1.6  # and is this wide
_LUT = 1024

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
_WHEEL_N = 2048
_L_MIN = 0.53
_DEG = _WHEEL_N / 360.0


def _wheel(lightness: float) -> np.ndarray:
    """Colours at even steps of OKLab hue, as linear RGB: the most saturated light at each hue, held to one lightness."""
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    # Blue and violet at full drive are far darker than the rest, so they take white until they reach a floor.
    for _ in range(24):
        low = (np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T)[:, 0] < _L_MIN
        rgb[low] += 0.02 * (1.0 - rgb[low])
    grid = np.arange(_WHEEL_N) * (360.0 / _WHEEL_N)
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1).astype(np.float32)


_WHEEL = _wheel(0.84)
# A solid body of light: full at its centre, zero at its edge, smooth at both. Indexed by squared distance.
_BUMP = np.square(1.0 - np.linspace(0.0, 1.0, _LUT)).astype(np.float32)
_BUMP[-1] = 0.0
# A flat-topped body: at full drive across most of its width, then a soft edge. The ball.
_FLAT = (1.0 - np.square(np.linspace(0.0, 1.0, _LUT))).astype(np.float32)
_FLAT[-1] = 0.0
# The same with an edge that comes in flat, for the fixtures' images: late in a fall they move fast.
_SOFT = (1.0 - np.square(np.linspace(0.0, 1.0, _LUT)) * (3.0 - 2.0 * np.linspace(0.0, 1.0, _LUT))).astype(np.float32)
# A wake by its age in laps: the ball's full drive just behind it, then the dye.
_LAG_MAX = 4.0
_WAKE = (_DYE + (1.0 - _DYE) * np.exp(-np.linspace(0.0, _LAG_MAX, _LUT) / 0.6)).astype(np.float32)
_FRESH = np.exp(-np.linspace(0.0, _LAG_MAX, _LUT) / 0.45).astype(np.float32)
_PULSE = (_DYE + (1.0 - _DYE) * np.exp(-np.linspace(0.0, _LAG_MAX, _LUT) / 0.3)).astype(np.float32)


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@functools.lru_cache(maxsize=4096)
def _h01(tag: str, k: int) -> float:
    """Hash of a fall's number to [0, 1). The number is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _turn(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Phase in radians of a cycle, reduced in float64 so months of uptime lose no precision."""
    return _TWO_PI * math.fmod(tt / period_s + offset, 1.0)


def _laps(s: Any, lap0: float) -> Any:
    """Laps completed s seconds after launch. Each lap is shorter by the factor _Q, so the count has no bound in a finite time."""
    return np.log(1.0 - np.clip(s * ((1.0 - _Q) / lap0), 0.0, 1.0 - _Q**_LAPS)) * (1.0 / math.log(_Q))


def _arc(arc0: Any, p: Any) -> Any:
    """Place on the arc of hues at lap count p: slow on the wide first lap, so the launch shows ember orange, and ice from lap _ICE on."""
    return arc0 + (_ARC_WALL - arc0) * np.minimum(np.maximum(p, 0.0) / _ICE, 1.0) ** 1.5


def _path(p: Any, fall: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Radius, azimuth and latitude of a fall's path at lap count p, about the heart."""
    tilt = fall["tilt0"] + (fall["tilt1"] - fall["tilt0"]) * _ss(0.0, _LAPS, p)
    # The high point moves on by the golden angle each lap, so the height of the path has a period of phi laps.
    return fall["r0"] * _Q**p, fall["az0"] + _TWO_PI * p, tilt * np.sin(_TWO_PI / _PHI * p + fall["node"])


def _xyz(r: Any, az: Any, lat: Any) -> tuple[Any, Any, Any]:
    return r * np.cos(lat) * np.cos(az), r * np.sin(lat), r * np.cos(lat) * np.sin(az)


def _build_geometry(pts: np.ndarray, cids: Any, lidx: Any, key: bytes) -> dict[str, Any]:
    n = len(pts)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0

    # The heart: the middle of the largest mass of LEDs, found by a few steps of mean shift at the venue's own scale.
    p64 = pts.astype(np.float64)
    off = np.linalg.norm(p64 - np.median(p64, axis=0), axis=1)
    band = max(float(np.median(off)), pitch)
    # Ties in the count go to the LED nearest the median, so the heart does not depend on the order of the LEDs.
    heart = p64[int(np.argmax(tree.query_ball_point(pts, band, return_length=True) - off / (float(off.max()) + 1.0)))]
    for _ in range(4):
        heart = p64[tree.query_ball_point(heart, band)].mean(axis=0)
    v = p64 - heart
    r = np.linalg.norm(v, axis=1)
    r0 = float(np.percentile(r, 60.0)) if float(r.max()) > 1e-6 else 1.0  # the first lap runs inside the main mass
    r0 = max(r0, 4.0 * pitch)
    body = 0.4 * r0  # radius of the ball and of its wake: several strands wide
    unit = v / np.maximum(r, 1e-9)[:, None]
    # The axis the falls circle is the thin axis of the main mass, so the loops lie where the LEDs are.
    pole = np.array([0.0, 1.0, 0.0])
    if int((r <= r0).sum()) >= 3:
        pole = np.linalg.eigh(np.cov(v[r <= r0].T))[1][:, 0]
        pole = pole * np.sign(pole[int(np.argmax(np.abs(pole)))])
    across = np.cross(pole, np.eye(3)[int(np.argmin(np.abs(pole)))])
    across /= np.linalg.norm(across)
    # Beyond the main mass a place is lit by direction alone, and late by its distance: light going out.
    beam = _ss(1.15 * r0, _PHI * r0, r)
    out_s = np.minimum(beam * np.maximum(r - r0, 0.0) / (_WIRE_S * r0), _FAR_S)

    # The two ends: the LED farthest from the heart, and the LED farthest from that one. A launch pulse runs in
    # from the end through every LED that lies in its direction.
    ends = []
    if n > 1:
        a = int(np.argmax(r))
        for e in (a, int(np.argmax(np.linalg.norm(pts - pts[a], axis=1)))):
            cone = np.square(np.clip(1.0 - np.sum(np.square(unit - unit[e]), axis=1) * (r0 / body) ** 2, 0.0, 1.0)) * _ss(0.9 * r0, 1.2 * r0, r)
            idx = np.flatnonzero(cone > 0.02)
            ends.append({"idx": idx, "w": (0.9 * cone[idx]).astype(np.float32), "in_s": np.minimum((r[idx] - r0) / (_WIRE_S * r0), _FAR_S).astype(np.float32), "dir": unit[e]})
    while len(ends) < 2:
        ends.append({"idx": np.zeros(0, np.intp), "w": np.zeros(0, np.float32), "in_s": np.zeros(0, np.float32), "dir": across * (1.0 - 2.0 * len(ends))})

    # Ghost wires: runs of consecutive LEDs on one controller that pass nearest the heart, each from its nearest
    # LED out along its longer side. A wire is cut where it jumps by more than four of its own pitches.
    codes = np.unique(np.asarray(cids), return_inverse=True)[1] if cids is not None and len(cids) == n else np.zeros(n, np.intp)
    index = np.asarray(lidx) if lidx is not None and len(lidx) == n else np.arange(n)
    order = np.lexsort((index, codes))
    step = np.linalg.norm(np.diff(pts[order], axis=0), axis=1)
    wired = (np.diff(codes[order]) == 0) & (np.diff(index[order]) == 1)
    own = np.array([np.median(step[wired & (codes[order][1:] == c)]) if np.any(wired & (codes[order][1:] == c)) else pitch for c in range(codes.max() + 1)])
    edges = np.concatenate([[0], np.flatnonzero(~wired | (step > 4.0 * np.maximum(own[codes[order][1:]], pitch))) + 1, [n]])
    ghosts = []
    for a, b in zip(edges[:-1], edges[1:]):
        run = order[a:b]
        root = int(np.argmin(r[run]))
        side = (run[root:] if len(run) - root >= root + 1 else run[root::-1])[:64]
        if len(side) >= 12 and r[run[root]] < 0.6 * r0:
            ghosts.append(side)
    ghosts = sorted(ghosts, key=lambda side: float(r[side[0]]) / len(side))[:8]  # near the heart, and long

    counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    far = np.flatnonzero(beam > 0.0)
    # The outside watches: each outlying fixture gets a plane of its own (its two widest axes), where a small
    # image of the ball circles once per lap. A thin fixture sees that circle edge on, as a runner.
    mirror = np.zeros((len(far), 2), np.float32)
    group = np.full(len(far), -1, np.intp)
    for c in np.unique(codes[far]):
        sel = np.flatnonzero(codes[far] == c)
        if len(sel) < 6:
            continue
        loc = p64[far[sel]] - p64[far[sel]].mean(axis=0)
        val, vec = np.linalg.eigh(np.cov(loc.T))
        vec = vec * np.sign(vec[np.argmax(np.abs(vec), axis=0), np.arange(3)])  # a fixed sign, so LED order cannot mirror the plane
        sx = math.sqrt(max(float(val[2]), 1e-12))
        sy = max(math.sqrt(max(float(val[1]), 0.0)), 0.35 * sx)
        mirror[sel] = np.stack([loc @ vec[:, 2] / sx, loc @ vec[:, 1] / sy], axis=1)
        group[sel] = c
    return {
        "key": key, "ref": None, "n": n, "pitch": pitch, "heart": heart, "r0": r0, "body": body, "trail": 0.65 * body, "ends": ends, "ghosts": ghosts,
        "tilt0": math.atan2(0.6 * float(np.percentile(np.abs(v @ pole), 90.0)), r0),  # the outer lap stays inside the venue
        "p": v.astype(np.float32), "r": r, "unit": unit, "pole": pole, "across": across, "beam": beam,
        "near": (1.0 - beam).astype(np.float32), "far": far, "far_beam": beam[far].astype(np.float32), "far_s": out_s[far],
        # The outside sees the fall redshifted: the farther a place, the more its hue holds back toward the launch
        # hue. So a long fixture is a run of hues and not one.
        "far_keep": (1.0 - 0.6 * np.clip((r[far] - r0) / (4.0 * r0), 0.0, 1.0)).astype(np.float32),
        "mirror": mirror, "mirror_w": (beam[far] * (group >= 0)).astype(np.float32), "group": group,
        "gain255": (np.clip(excess**-0.25, 0.6, 1.0) * np.float32(255.0))[:, None],
        "falls": {},
    }  # fmt: skip


def _fall(k: int, geo: dict[str, Any]) -> dict[str, Any]:
    """Everything about fall k that does not change while it runs. Built once, when the fall first shows."""
    fall = geo["falls"].get(k)
    if fall is not None:
        return fall
    which = 1 - k % 2  # the ends take turns
    end = geo["ends"][1 - which]
    late = 2.2 + 4.3 * _h01("late", k)  # seconds the spark trails the ball: the time the ghosts have
    # The spark seals the heart 0.3 s before the slot ends, as the next fall leaves the other end.
    lap0 = (_SLOT - 0.3 - late) * (1.0 - _Q) / (1.0 - _Q**_LAPS)
    tilt0 = geo["tilt0"]
    # Each fall circles its own axis: the thin axis of the venue, leant up to 34 degrees to a side of its own, and
    # in a sense of its own. So no two falls draw the same spiral, and no place always gets the bright part.
    lean, round_ = 0.6 * _h01("lean", k), _TWO_PI * _h01("lean-to", k)
    pole = math.cos(lean) * geo["pole"] + math.sin(lean) * (math.cos(round_) * geo["across"] + math.sin(round_) * np.cross(geo["pole"], geo["across"]))
    e1 = end["dir"] - (end["dir"] @ pole) * pole
    if float(np.linalg.norm(e1)) < 1e-6:
        e1 = np.cross(pole, np.eye(3)[int(np.argmin(np.abs(pole)))])
    e1 /= np.linalg.norm(e1)
    frame = np.stack([e1, pole, (1.0 if _h01("sense", k) < 0.5 else -1.0) * np.cross(e1, pole)])
    local = geo["unit"] @ frame.T
    az, lat = np.arctan2(local[:, 2], local[:, 0]), np.arcsin(np.clip(local[:, 1], -1.0, 1.0))
    fall = {
        "k": k, "end": end, "lap0": lap0, "r0": geo["r0"], "az0": 0.0, "tilt0": tilt0, "frame": frame.T,
        "tilt1": math.radians(34.0 + 30.0 * _h01("tilt", k)),
        "t0": k * _SLOT,
        "fall_s": lap0 * (1.0 - _Q**_LAPS) / (1.0 - _Q),
        "late": late,
        "arc0": -_ORANGE * (1 - which),  # where on the arc of hues the fall starts: ember orange or amber orange
        "ghost_pick": _h01("ghost", k), "ghost_hue": _h01("ghost-hue", k),
    }  # fmt: skip
    # The path starts in the direction of its end.
    fall["node"] = math.asin(max(-1.0, min(1.0, math.asin(max(-1.0, min(1.0, float(end["dir"] @ pole)))) / max(tilt0, 1e-6))))
    if _h01("node", k) < 0.5:
        fall["node"] = math.pi - fall["node"]  # the same start, rising or falling

    # For every LED and every lap, how near the path passes and the lap count at that moment. Inside the main
    # mass the distance is the true one. Beyond it only the direction counts.
    frac = np.mod(np.round(az / _TWO_PI, 9), 1.0)  # the end LED sits at az 0 to within rounding: snap it, or LED order picks its lap
    laps = frac[None, :] + np.arange(int(_LAPS) + 1)[:, None]
    pr, _, plat = _path(laps, fall)
    r, beam = geo["r"], geo["beam"]
    gap = (r - pr) * np.where(r > pr, 1.0 - beam, 1.0)
    d2 = np.square(gap) + 2.0 * (1.0 - np.cos(lat - plat)) * ((1.0 - beam) * r * pr + beam * geo["r0"] ** 2)
    # The wake is a ribbon that narrows as the laps do, so the spiral stays a line with the floor between its
    # turns. Outside the main mass it is as wide as the ball.
    wide = geo["trail"] * _Q ** (_NARROW * laps) * (1.0 - beam) + geo["body"] * beam
    weight = np.where(laps <= _LAPS, np.clip(1.0 - np.square(d2 / np.square(wide)), 0.0, 1.0), 0.0)  # flat-topped: the ribbon is at full drive across most of its width
    best = np.argsort(-weight, axis=0)[:2]
    cols = np.arange(geo["n"])
    fall["lap"] = [laps[best[j], cols].astype(np.float32) for j in range(2)]
    fall["w"] = [weight[best[j], cols].astype(np.float32) for j in range(2)]
    fall["arc"] = _arc(fall["arc0"], fall["lap"][0]).astype(np.float32)
    fall["rest"] = fall["arc"] + np.float32(_REST) * (np.float32(_ARC_REST) - fall["arc"])
    # Outside, every lap is heard, each fainter than the last by the golden ratio: the outside sees a fall fade.
    far = geo["far"]
    fall["far_lap"] = laps[:, far].astype(np.float32)
    fall["far_w"] = (0.8 * weight[:, far] * _Q ** (2.0 * np.floor(laps[:, far]))).astype(np.float32)
    fall["far_arc"] = (fall["arc0"] + (_arc(fall["arc0"], laps[:, far]) - fall["arc0"]) * geo["far_keep"]).astype(np.float32)
    # Where on its lap the ball passes each outlying fixture: the image there is at its own start at that moment.
    turn = np.zeros(len(far), np.float32)
    for c in np.unique(geo["group"][geo["group"] >= 0]):
        sel = geo["group"] == c
        turn[sel] = math.atan2(float(np.sin(az[far[sel]]).mean()), float(np.cos(az[far[sel]]).mean())) / _TWO_PI
    fall["far_turn"] = turn
    fall["far_rest"] = fall["far_arc"] + np.float32(_REST) * (np.float32(_ARC_REST) - fall["far_arc"])
    geo["falls"][k] = fall
    for old in [j for j in geo["falls"] if j < k - 9]:
        del geo["falls"][old]
    return fall


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render The Sealed Fall onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    ghost_amt = float(np.clip(params.get("ghosts", DEFAULTS["ghosts"]), 0.0, 1.5))
    wake_amt = float(np.clip(params.get("wake", DEFAULTS["wake"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))

    cids, lidx = getattr(ctx, "controller_ids", None), getattr(ctx, "led_indices", None)
    geo = _LIVE.get("geo")
    if geo is None or geo["ref"][0] is not xyz or geo["ref"][1] is not cids or geo["ref"][2] is not lidx:
        # The engine passes the same arrays every frame, so hash only when one of them is a new object.
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        digest = hashlib.blake2b(pts.tobytes(), digest_size=8)
        if cids is not None and len(cids) == n:
            digest.update("\0".join(map(str, cids)).encode())
        if lidx is not None and len(lidx) == n:
            digest.update(np.ascontiguousarray(lidx, dtype=np.int64).tobytes())
        key = digest.digest()
        if geo is None or geo["key"] != key:
            geo = _LIVE["geo"] = _build_geometry(pts, cids, lidx, key)
        geo["ref"] = (xyz, cids, lidx)

    # ── The palette: ember at launch, ice blue at the wall, swaying a little as one ───────────────
    # The arc runs down the wheel from ember through magenta and violet to ice, never through yellow or green,
    # which read olive on these LEDs.
    anchor = _HUE_EMBER + 6.0 * math.sin(_turn(tt, _period(9)) + 0.8 * math.sin(_turn(tt, _period(8), 0.3)))
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, glint = params.get("_music_tail", (0.0, 0.0, 0.0))
    body2 = np.float32((_LUT - 1) / (geo["body"] * (1.0 + 0.28 * beat)) ** 2)
    _, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    dye = np.float32(0.55 + (0.75 + 0.08 * mid) * wake_amt)  # the slider scales the wake between a faint and a full dye
    far = geo["far"]
    # Every LED shows one hue: the mean place on the arc of all the light that reaches it, weighted by the fourth
    # power of each level, so the brightest light decides and a handover still takes several frames. Mixing the
    # colours themselves would turn orange over blue into a pale wash.
    lvl = np.full(n, _FLOOR, np.float32)
    den = np.full(n, (0.6 * _FLOOR) ** 4, np.float32)  # a wake keeps its own hue until it is well under the floor
    num = den * np.float32(_ARC_REST)  # the floor rests on steel blue, so the warm part of every spiral stands out
    accents = []  # (LED indices or None, colour, alpha): light outside the arc, laid over at the end

    # Advance the whole fall together so the spark, wake and head stay on one spiral.
    tt += 0.42 * swell + 0.16 * beat
    k_now = math.floor(tt / _SLOT)
    for k in range(k_now - 7, k_now + 2):
        if not -14.0 < tt - k * _SLOT < _SLOT + 12.0 + _DYE_S:
            continue
        fall = _fall(k, geo)
        s = tt - fall["t0"]  # seconds since the ball left its end
        seal = fall["fall_s"] + fall["late"]  # the moment the spark reaches the heart
        gone = float(_ss(seal + 10.0, seal + 10.0 + _DYE_S, s))
        if gone >= 1.0:
            continue
        p_head = float(_laps(s, fall["lap0"]))

        # ── The wake: each LED lights when the ball passes its place on the path, then keeps a dye ──
        if s > 0.0:
            done = s > seal + 14.0  # the fall is over and its dye no longer changes: keep it
            scale = dye * np.float32(1.0 - gone)
            if done and "dye" in fall:
                level, w, wa = fall["dye"]
                lvl = np.maximum(lvl, level * scale)
                scale4 = scale * scale
                scale4 *= scale4
                num += wa * scale4
                den += w * scale4
            else:
                rest = np.float32(float(_ss(seal, seal + 12.0, s)))  # after the seal the bright part of the wake settles
                # A wake comes up under the ball in half a second or more, so it never switches on.
                rise = np.float32(1.0 / max(0.03, 0.5 / (fall["lap0"] * _Q**p_head)))
                level = None
                for lap, w in zip(fall["lap"], fall["w"]):
                    lag = np.float32(p_head) - lap
                    i = np.clip(lag * np.float32((_LUT - 1) / _LAG_MAX), 0.0, _LUT - 1.0).astype(np.intp)
                    part = w * (_WAKE[i] + (np.float32(_DYE) - _WAKE[i]) * rest) * np.clip(lag * rise, 0.0, 1.0)
                    if level is None:
                        level, fresh = part, _FRESH[i] * (np.float32(1.0) - rest)
                    else:
                        level = np.maximum(level, part)
                # A wake slides a little along the arc toward the ground after the ball has passed, so the
                # tail of a ball is a run of hues and a ball stands out from its own wake.
                arc = fall["arc"] + (fall["rest"] - fall["arc"]) * (np.float32(1.0) - fresh)
                if len(far):  # outside the main mass: one pulse for each lap, late by the distance
                    lag = _laps(s - geo["far_s"], fall["lap0"]).astype(np.float32)[None, :] - fall["far_lap"]
                    i = np.clip(lag * np.float32((_LUT - 1) / _LAG_MAX), 0.0, _LUT - 1.0).astype(np.intp)
                    pulse = fall["far_w"] * (_PULSE[i] + (np.float32(_DYE) - _PULSE[i]) * rest) * _ss(0.0, 1.0, lag * (rise * np.float32(0.4)))
                    pulse *= geo["far_beam"]
                    mine = level[far] * geo["near"][far]
                    there = fall["far_arc"] + (fall["far_rest"] - fall["far_arc"]) * (np.float32(1.0) - _FRESH[i] * (np.float32(1.0) - rest))
                    w = np.square(pulse)
                    w *= w
                    m = np.square(mine)
                    m *= m
                    arc[far] = ((w * there).sum(axis=0) + m * arc[far]) / (w.sum(axis=0) + m + np.float32(1e-12))
                    level[far] = pulse.max(axis=0) + mine
                # Weights are taken the same way whether or not the dye is kept, so keeping it changes no bit.
                w = np.square(np.square(level))
                wa = w * arc
                if done:
                    fall["dye"] = (level, w, wa)
                lvl = np.maximum(lvl, level * scale)
                scale4 = scale * scale
                scale4 *= scale4
                num += wa * scale4
                den += w * scale4

        if s > seal + 3.0:
            continue
        arc_head = float(_arc(fall["arc0"], p_head))

        # ── The launch: a pulse runs in from the end through everything in its direction, and the ball swells ──
        end = fall["end"]
        if s < 3.0 and len(end["idx"]):
            pulse = end["w"] * np.square(np.clip(1.0 - np.square((np.float32(s) + end["in_s"]) / np.float32(1.9)), 0.0, 1.0))
            pulse *= np.float32(float(_ss(-14.0, -11.0, s)))
            w = pulse * pulse
            w *= w
            lvl[end["idx"]] = np.maximum(lvl[end["idx"]], pulse)
            num[end["idx"]] += w * np.float32(arc_head)
            den[end["idx"]] += w

        # ── The ball, and the spark that trails it ──────────────────────────────────────────────
        shut = float(_ss(seal - 0.1, seal + 1.1, s))  # the ball goes out as the seal flashes
        if s > -1.0:
            hx, hy, hz = fall["frame"] @ np.array(_xyz(*_path(p_head, fall)))
            d2 = np.square(geo["p"][:, 0] - np.float32(hx)) + np.square(geo["p"][:, 1] - np.float32(hy)) + np.square(geo["p"][:, 2] - np.float32(hz))
            # Brightness grows as the fourth root of the compression.
            gain = min(1.0, 0.9 * _Q ** (-p_head / 4.0)) * float(_ss(-1.0, 1.2, s)) * (1.0 - shut)
            # The ball starts wider than its wake and draws in as its loops do, so at the heart it is
            # small and the ghosts can be seen to leave it.
            shrink = np.float32((_BALL * _Q ** (_NARROW * p_head)) ** -2)
            ball = _FLAT[np.minimum(d2 * (body2 * shrink), _LUT - 1.0).astype(np.intp)] * (geo["near"] * np.float32(gain))
            # The ball is laid over the venue as light and not mixed into the hue: late in a fall its ice is far
            # from its own ember on the arc, and a hue that crossed the arc at the ball's leading edge would jump.
            accents.append((None, _WHEEL[int((anchor - arc_head) * _DEG) & (_WHEEL_N - 1)], ball))
            # A pale core, so the head of the comet reads against a venue that is all strong colour.
            core = _BUMP[np.minimum(d2 * (body2 * shrink * np.float32(3.5)), _LUT - 1.0).astype(np.intp)] * (geo["near"] * np.float32(gain))
            accents.append((None, _WHEEL[int((anchor - arc_head) * _DEG) & (_WHEEL_N - 1)] * np.float32(0.2) + np.float32(0.8), core))
            # Each outlying fixture shows an image of the ball circling it, once per lap and quicker as the laps are.
            if len(far):
                a = np.float32(_TWO_PI) * (np.float32(p_head + 0.08 * treble + 0.05 * echo) - fall["far_turn"])
                d2 = np.square(geo["mirror"][:, 0] - np.float32(_RING) * np.cos(a)) + np.square(geo["mirror"][:, 1] - np.float32(_RING) * np.sin(a))
                spot = _SOFT[np.minimum(d2 * np.float32((_LUT - 1) / _SPOT**2), _LUT - 1.0).astype(np.intp)] * (geo["mirror_w"] * np.float32(gain))
                held = np.float32(fall["arc0"]) + np.float32(arc_head - fall["arc0"]) * geo["far_keep"]
                accents.append((far, _WHEEL.take((np.float32(anchor * _DEG) - held * np.float32(_DEG)).astype(np.intp) & (_WHEEL_N - 1), axis=0), spot))
        s_spark = s - fall["late"]
        if 0.0 < s_spark and s < seal + 0.6:
            p_spark = float(_laps(s_spark, fall["lap0"]))
            sx, sy, sz = fall["frame"] @ np.array(_xyz(*_path(p_spark, fall)))
            d2 = np.square(geo["p"][:, 0] - np.float32(sx)) + np.square(geo["p"][:, 1] - np.float32(sy)) + np.square(geo["p"][:, 2] - np.float32(sz))
            # The trailing sparks inherit the star's earlier size as it falls.
            spark_body2 = np.float32((_LUT - 1) / (geo["body"] * (1.0 + 0.24 * echo + 0.10 * glint)) ** 2)
            spark = _BUMP[np.minimum(d2 * (spark_body2 * np.float32(4.0)), _LUT - 1.0).astype(np.intp)] * geo["near"]
            gain = min(1.0, 0.55 * _Q ** (-p_spark / 4.0)) * float(_ss(0.0, 2.0, s_spark)) * (1.0 - float(_ss(seal - 0.4, seal + 0.6, s)))
            pale = _WHEEL[int((anchor - _arc(fall["arc0"], p_spark)) * _DEG) & (_WHEEL_N - 1)] * np.float32(0.4) + np.float32(0.6)
            accents.append((None, pale, spark * np.float32(gain)))

        # ── The rival futures: ghosts creep out of the heart along single wires until the spark arrives ──
        opened = s - (fall["fall_s"] - 2.5)
        if opened > 0.0 and ghost_amt > 0.01 and geo["ghosts"]:
            count = min(len(geo["ghosts"]), 2 + int(round(5.0 * ghost_amt)))
            first = int(fall["ghost_pick"] * len(geo["ghosts"]))
            for j in range(count):
                wire = geo["ghosts"][(first + int(round(j * len(geo["ghosts"]) / _PHI))) % len(geo["ghosts"])]
                q = np.arange(len(wire), dtype=np.float32)
                tip = 9.0 * (opened - 0.3 * j)  # nine LEDs a second, with a soft tip: faster outruns the frame rate
                ghost = _ss(0.0, 6.0, np.float32(tip) - q) * (1.0 - _ss(0.0, 1.2, np.float32(s - seal + 0.6) - q * np.float32(0.02)))
                # Ghost hues step round the whole wheel by the golden angle: every hue shows while the future is open.
                accents.append((wire, _WHEEL[int(360.0 * math.fmod(fall["ghost_hue"] + j / _PHI, 1.0) * _DEG) & (_WHEEL_N - 1)] * np.float32(0.6) + np.float32(0.4), ghost))

        # ── The seal: a white ball flashes at the heart, about 0.4 units across, for about a second ──
        # Its edges in time take 0.45 s, so no LED steps far in one frame even at 28 frames a second.
        age = s - seal
        if 0.0 < age < 1.6:
            flash = _BUMP[np.minimum(np.square(geo["r"]) * np.float32((_LUT - 1) / (0.62 * geo["body"]) ** 2), _LUT - 1.0).astype(np.intp)]
            pale = _WHEEL[int((anchor - _ARC_WALL) * _DEG) & (_WHEEL_N - 1)] * np.float32(0.15) + np.float32(0.85)
            accents.append((None, pale, flash * np.float32(0.95 * float(_ss(0.0, 0.45, age)) * (1.0 - float(_ss(1.0, 1.6, age))))))

    arc = num / den
    hue = (np.float32(anchor * _DEG) - arc * np.float32(_DEG)).astype(np.intp)
    rgb = _WHEEL.take(hue & (_WHEEL_N - 1), axis=0)
    rgb += (np.float32(1.0) - rgb) * (np.float32(0.1) * _ss(np.float32(_ARC_WALL - 30.0), np.float32(_ARC_WALL), arc))[:, None]  # blue turns to ice
    rgb *= lvl[:, None]
    for idx, colour, alpha in accents:
        if idx is None:
            rgb += (colour - rgb) * alpha[:, None]
        else:
            rgb[idx] += (colour - rgb[idx]) * alpha[:, None]

    # ── Dense-cluster damping and a clean dark floor ──────────────────────────────────────────────
    out = np.minimum(rgb * geo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
