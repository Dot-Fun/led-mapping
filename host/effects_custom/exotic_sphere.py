"""Twin Rings: single rings of light draw themselves, close and vanish. One pair of rings tries to close and cannot.

Source: github.com/openai/math, family 381, "Exotic four-spheres and the smooth Poincare conjecture" (six
manuscripts, 2026-12-04, machine-written and not yet checked by others, read as raw research data). Used here:
"Exotic four-spheres detected by Khovanov homology" (X), "Polynomial monopole degrees and infinitely many exotic
four-spheres" (D) and "The connected-sum monoid of smooth homotopy four-spheres" (M, from its abstract).

What the papers claim, and what it would unlock. Until now nobody could tell one smooth four-dimensional sphere
from another. Every candidate that was studied turned out to be the standard sphere, and on the standard sphere
every closed surface misses a point, lies in a ball, and reduces to a multiple of the empty surface. Paper X
builds spheres that carry a torus whose twin copies, one of each orientation, never reduce: j pairs are linearly
independent for every j (Theorem 1.1). If this holds, the simplest four-dimensional shape has infinitely many
smooth kinds, and Khovanov homology tells them apart. The unlock stays inside mathematics. The papers claim no
use outside it, and this mode claims none.

What each part of the light is:
  * A single ring is a closed surface in the standard sphere, the world before the theorem. A lime light starts
    to run round it and draws it behind itself. After one trip the ring is closed, it glows whole for a few
    seconds, then it vanishes where it stands. It keeps its size the whole time. A few single rings at a time
    live round the edge of the venue, on the fixtures and the thin runs of wire, but not in its heart.
  * The pair in the heart of the venue is the torus of Theorem 1.1 with its two copies: two rings on one centre
    that share a diameter and turn about it in opposite senses, a magenta light on one and a green light on the
    other, running in opposite senses too. The two orientations carry a representation and its dual, so the two
    lights take a hue and its complement. The two rings span the strand forest and turn in 18 and 11 s. A pair
    never closes: each light draws about three quarters of its ring and no more, so a pair always reads as two
    open rings, and a single always closes.
  * The attempt. About every half minute the pair does what a closed surface does in the standard sphere: both
    rings draw in to their centre. Where the two lights meet, a white core 0.3 units across shows for over 1 s.
    A hue and its complement add to white, and white is the empty surface the pair would become if it could
    cancel. It cannot. It springs back open the same way it drew in, with a new hue pair.
  * One more pair. Each failed attempt sends a pair with the old hues out to a place of its own in the venue,
    where it runs for about forty seconds and then sails off the lights. None of them closes. This is the
    linear independence of 0, 1, 2, ... pairs, and the connected sums of papers D and M, whose powers are
    pairwise different. The pair in the heart stays.

Accuracy. In the proof the pair is two parallel copies of one torus inside a four-dimensional space. Two rings
on one centre is a three-dimensional picture of that, not a model of it. The count of pairs in the theorem has
no upper limit. A venue of thin wires shows few large things better than many small ones, so at most two pairs
are out at once, and each sails off as a newer one settles.

Form. A thin ring does not read on this venue: LEDs are dense along a strand and sparse between strands, so a
tube of light across the forest lights scattered runs of wire. Each ring is drawn by the light that runs round
it: a fat bright head wider than the gap between strands, round in front, and a tail that follows the circle
itself, thinner and dimmer, over more than half the loop. The eye joins the moving head and its curved tail
into a ring. Each ring is a rigid body in full rotation: its plane turns about a diameter that wanders, so the
light moves along all three axes, and no quantity in the mode depends on height alone. Where the LEDs are few,
as on the stairs, the rings are larger. On a small dense fixture they are smaller. LEDs that no light reaches
rest at a blue-violet night level, never at black.

Colour, in OKLab hue and linear light. All hues come from one table of the most saturated light the LEDs can
make at each hue angle, levelled in lightness. The night is a deep blue-violet at about a quarter of a ring's
drive, dark beside a ring but never black, even on the dense fixtures. Single rings are lime to chartreuse, the far side of the wheel from the
night, so a ring stands out from any side and nothing about it is gold. A pair is magenta against green: true OKLab complements. Its green lies
about 20 degrees bluer than the lime of the singles, and its magenta is a hue that nothing else shows, so a
guest can count the pairs from any side. Each tail turns its hue a short way along the wheel as it thins.
Where two lights overlap, the stronger one shows. Where they are equally strong, both give way and the night
shows between them, so two hues never add to a pale mix. White appears only where a pair tries to cancel and
fails. Hue changes by rotation, never by a cross-fade of RGB.

Golden ratio. The two lights of a pair run round their rings with periods in ratio phi, in opposite senses, and
the two planes turn with periods in ratio phi, so the pair never comes back into step. Each new pair steps its
hue by the golden section of its arc, so no two pairs alive together share a hue. The periods of the single
rings at different sites stand in powers of phi.

Sliders. `singles` sets how many single rings are alive. `halo` sets how far the glow of a light reaches.

Nothing loops. Time is wall time from the scene helper. Epochs, attempts, places and single rings all come from
hashes of unbounded counters. Output is linear light (the controllers run with gamma correction off). The mode
reads LED positions only. It uses no scan data: nothing in this picture would be better for it.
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

NAME = "Twin Rings"
DESCRIPTION = (
    "Lime rings of light draw themselves, close and vanish round a dark blue-violet venue. In the heart a magenta "
    "ring and a green ring span the forest, turn on one centre in opposite senses and never close. About every "
    "half minute they draw in to cancel, cannot, flash a white core and spring open, and each failure sends one "
    "more pair out to a place of its own, where it glows a while and then sails off the lights."
)
DEFAULTS = {
    "speed": 1.0,
    "singles": 0.45,
    "halo": 0.6,
}


def _load_extras():
    name = "ledmap_scene_extras"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("_scene_extras.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


_EXTRAS = _load_extras()

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
# The venue's places live here, not in ctx.state: Studio clears ctx.state each time a controller drops or returns.
_LIVE: dict[str, Any] = {}

# Sizes in LED pitches.
_CROWD = 23.0  # the heart is where the most LEDs lie within this distance
_HEART_R = 32.0  # radius of the two rings of the pair in the heart: they span the strand forest
_HEART_TUBE = 8.0  # radius of the line of light that draws them, so each ring lights long runs on many strands
_PLACE_R = 22.0  # rings of a pair at a place of its own
_PLACE_TUBE = 6.0
_SINGLE_TUBE = 6.0
_CORE = 7.5  # radius of the white core of an attempt: 0.3 units across on this venue
_ROOMY_REF = 6.5  # a light should hold about 40 LEDs within this many pitches, or its rings grow
_PLACES = 7  # places a pair can be sent to, one per attempt of an epoch
_APART = 34.0  # least distance between two places
_ROAM_SITES = 10

_SLOT_S = 26.0  # seconds from one attempt of the pair to the next, so one shows inside any 30 s
_EPOCH_SLOTS = _PLACES
_DWELL = 1.6  # a pair that was sent out stays this many slots, so at most two are out at once
_DRAW_S = 4.0  # an attempt draws in for 4 s, holds the core, and springs open in 4 s
_HOLD_S = 1.2
_ATTEMPT_S = 2.0 * _DRAW_S + _HOLD_S
_SEND = _DRAW_S + 0.6  # the pair that is sent out peels off inside the white core
_SMALL = 0.15  # size of the pair at the middle of an attempt, as a share of its full size
_TURN_S = 18.0  # one turn of the plane of a ring of a pair. The other ring takes phi times less, the other way
_SINGLE_TURN_S = 34.0  # a single ring turns slower, so it can be seen to close
_ROUND_S = 22.0  # one trip of the light round a ring of the heart pair. Its partner takes phi times less
_NIGHT_HUE = 280.0  # deep blue-violet
_NIGHT_LEVEL = 0.25  # a quarter of the drive of a ring: dark beside a ring, but not black on a rig at low master
_HELD = 0.22  # the mean light of the venue is held near this share of full drive
_SINGLE_HUE = 125.0  # single rings lie within 5 degrees of this lime
_SINGLE_SLIDE = 16.0  # and their tails turn toward green
_MAGENTA = 321.0  # the warm light of a pair lies 9 degrees from here toward rose
_MAGENTA_SLIDE = -40.0  # its tail turns toward violet, the hue of the night
_GREEN_SLIDE = 8.0  # the tail of the green light turns a little toward spring green
_PAIR_DRAWN = 0.78  # a light of a pair draws this share of its ring, never all of it
_PAIR_EVEN = 0.6  # the end of the tail of a pair keeps this share of its light
_TAIL = 0.92  # light of the tail just behind the head, as a share of the head
_FAT = 1.2  # the head is this much wider than the tube
_LINE = 0.95  # and the line of its tail this much narrower
_DRAWN = 0.55  # behind it the head is drawn out
_DRAWN_OUT = 1.0 / math.sqrt(1.0 - _DRAWN)
_WHITE = np.array([1.0, 0.94, 0.88], dtype=np.float32)

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _sf(a: float, b: float, x: float) -> float:
    """_ss for one number, without the cost of an array."""
    u = min(1.0, max(0.0, (x - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


def _wheel(lightness: float, darkest: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB, each the most saturated the LEDs can make.

    Hues lighter than `lightness` are driven lower (OKLab lightness is the cube root of light). Hues darker than
    `darkest` take a trace of white, or a blue ring would sink below a magenta one.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]
    for _ in range(4):
        light = (np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T)[:, 0]
        rgb = rgb + (1.0 - rgb) * (0.35 * np.clip((darkest - light) / (1.0 - light), 0.0, 1.0))[:, None]
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1).astype(np.float32)


_VIVID = _wheel(0.88, 0.52)
_VIVID_T = np.ascontiguousarray(_VIVID.T)
_NIGHT = _wheel(0.88, 0.38)[int(2.0 * _NIGHT_HUE)] * np.float32(_NIGHT_LEVEL)  # the night takes less white: it is deep

# Profiles across the line of light, as functions of the distance from the ring in widths (0 to _LUT_END).
# Level: a full core, a shoulder at the wall of the line, then the halo. Slide: how far the hue has turned.
_LUT_N = 512
_LUT_END = 2.4
_LUT_X = np.linspace(0.0, _LUT_END, _LUT_N)
_LUT_SCALE = np.float32((_LUT_N - 1) / _LUT_END)
_X = [0.0, 0.5, 0.8, 1.0, 1.4, 1.9, 2.15, 2.4]
_LEVEL_Y = [1.0, 1.0, 0.95, 0.82, 0.6, 0.36, 0.16, 0.0]
_SLIDE = np.interp(_LUT_X, _X, [0.0, 0.0, 0.04, 0.12, 0.4, 0.75, 0.95, 1.0]).astype(np.float32)


def _h01(tag: str, k: int) -> float:
    """Hash of a counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _pair_hues(g: int) -> tuple[float, float]:
    """Magenta and green hue of pair number g: complements, stepping by the golden section of a 9 degree arc."""
    magenta = _MAGENTA + 9.0 * ((g / _PHI) % 1.0)
    return magenta, magenta - 180.0


def _far_points(pts: np.ndarray, taken: list[np.ndarray], count: int, apart: float) -> list[int]:
    """Indices of up to `count` points, each the farthest from those taken, and at least `apart` from them."""
    if not len(pts):
        return []
    d = np.min([np.linalg.norm(pts - c, axis=1) for c in taken], axis=0)
    out: list[int] = []
    while len(out) < count:
        j = int(np.argmax(d))
        if d[j] < apart:
            break
        out.append(j)
        d = np.minimum(d, np.linalg.norm(pts - pts[j], axis=1))
    return out


def _build(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    n = len(pts)
    p64 = pts.astype(np.float64)
    tree = cKDTree(p64)
    near = tree.query(p64, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    reach_of = lambda radius, tube: (radius + _LUT_END * _FAT * 1.15 * tube) * pitch  # noqa: E731

    # The heart: the middle of the fullest part of the venue.
    crowd = np.asarray(tree.query_ball_point(p64, _CROWD * pitch, return_length=True))
    top = p64[int(np.argmax(crowd))]
    heart = p64[tree.query_ball_point(top, 0.5 * _CROWD * pitch)].mean(axis=0)
    local = np.asarray(tree.query_ball_point(p64, 15.0 * pitch, return_length=True))
    solid = local >= np.percentile(local, 20)

    def settle(i: int) -> np.ndarray:
        return p64[tree.query_ball_point(p64[i], 10.0 * pitch)].mean(axis=0)

    # Places for the pairs that are sent out, far from the heart and from each other, and sites for single rings.
    cand = np.flatnonzero(solid)
    places = [settle(cand[j]) for j in _far_points(p64[cand], [heart], _PLACES, _APART * pitch)]
    for apart in (_APART, 0.6 * _APART):  # a small venue has few full places, so thin runs and nearer spots serve
        places += [settle(j) for j in _far_points(p64, [heart] + places, _PLACES - len(places), apart * pitch)]
    # Single rings also live on the thin runs of wire, so no part of the venue is left out. The heart is the pair's.
    roam = [settle(j) for j in _far_points(p64, [heart] + places, _ROAM_SITES, 24.0 * pitch)]
    roam = [c for c in roam if np.linalg.norm(c - heart) > 1.3 * _HEART_R * pitch]

    def roomy_at(c: np.ndarray) -> float:
        """How much larger the rings are at c, so that a light holds about 40 LEDs wherever it is.

        On a single run of wire the rings are larger (their lines thicken only by the square root). On a small dense fixture they are smaller: a head larger than
        its fixture would fill it with one flat colour.
        """
        d = np.sort(np.linalg.norm(p64[tree.query_ball_point(c, 1.6 * _ROOMY_REF * pitch)] - c, axis=1))
        return float(np.clip(d[39] / (_ROOMY_REF * pitch), 0.6, 1.6)) if len(d) >= 40 else 1.6

    roomy, roam_roomy = [roomy_at(c) for c in places], [roomy_at(c) for c in roam]

    def index(c: np.ndarray, reach: float) -> np.ndarray:
        return np.asarray(tree.query_ball_point(c, reach), dtype=np.intp)

    def along(a: np.ndarray, b: np.ndarray, reach: float) -> np.ndarray:
        """The LEDs a pair can reach on its way from a to b."""
        ab = b - a
        s = np.clip((p64 - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        return np.flatnonzero(np.linalg.norm(p64 - a - s[:, None] * ab, axis=1) < reach).astype(np.intp)

    def way_out(c: np.ndarray, k: float = 1.0) -> np.ndarray:
        """Where a pair of size k that leaves from c is once its light has passed the last LED: outward and upward."""
        flat = (c - heart) * np.array([1.0, 0.0, 1.0])
        norm = float(np.linalg.norm(flat))
        d = (flat / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])) * 0.8 + np.array([0.0, 0.6, 0.0])
        return c + d * (float(np.max((p64 - c) @ d)) + 1.05 * k * reach_of(_PLACE_R, _PLACE_TUBE))

    # The light of the rings is damped on dense clusters so a tight fixture never blows out. Ordinary strands get a
    # gain of exactly 1. The night is not damped, so a dense fixture keeps its ground.
    tight = np.asarray(tree.query_ball_point(p64, 6.0 * pitch, return_length=True), dtype=np.float64)
    excess = np.maximum(1.0, tight / (2.5 * max(1.0, float(np.median(tight)))))
    gain = np.clip(1.0 / np.sqrt(excess), 0.3, 1.0)
    outs = [way_out(c, k) for c, k in zip(places, roomy)]
    small = reach_of(_HEART_R * _SMALL, 1.4 * _HEART_TUBE)
    return {
        "key": key,
        "ref": None,
        "pts": pts,
        "tree": tree,
        "xyz": [np.ascontiguousarray(pts[:, k]) for k in range(3)],
        "pitch": pitch,
        "heart": heart,
        "heart_idx": index(heart, max(reach_of(_HEART_R, _HEART_TUBE), small)),
        "heart_out": way_out(heart),
        "places": places,
        "place_idx": [index(c, k * reach_of(_PLACE_R, _PLACE_TUBE)) for c, k in zip(places, roomy)],
        "roomy": roomy,
        "place_out": outs,
        "place_in_idx": [along(heart, c, max(k * reach_of(_PLACE_R, _PLACE_TUBE), small)) for c, k in zip(places, roomy)],
        "place_out_idx": [along(c, o, k * reach_of(_PLACE_R, _PLACE_TUBE)) for c, o, k in zip(places, outs, roomy)],
        "roam": roam,
        "roam_roomy": roam_roomy,
        "roam_place": [next((s for s, home in enumerate(places) if np.linalg.norm(home - c) < 2.0 * _PLACE_R * pitch), -1) for c in roam],
        "all": np.arange(n, dtype=np.intp),
        "gain255": (gain * 255.0).astype(np.float32)[:, None],
        "even": float(gain.mean() * 255.0),
        "hold": float(_ss(30.0, 200.0, n)),  # a handful of LEDs cannot average anything, so nothing is held
        "plans": {},
        "lanes": {},
        "cast": {},
    }


def _plan(topo: dict[str, Any], e: int) -> list[dict[str, Any]]:
    """The pairs of epoch e: when the heart pair makes each attempt, where it sends the pair, and when that pair leaves."""
    plans = topo["plans"]
    if e not in plans:
        if len(plans) > 6:
            plans.clear()
        places, pitch, heart = topo["places"], topo["pitch"], topo["heart"]
        def order_of(k: int) -> list[int]:
            return sorted(range(len(places)), key=lambda s: _h01(f"order{s}", k))

        order = order_of(e)
        if len(order) > 1 and order[0] == order_of(e - 1)[-1]:  # never send two pairs in a row to one place
            order[0], order[1] = order[1], order[0]
        t0 = e * _EPOCH_SLOTS * _SLOT_S
        out = []
        for j in range(_PLACES):
            g = e * _PLACES + j
            at = t0 + (0.5 + j + 0.15 * (_h01("attempt", g) - 0.5)) * _SLOT_S
            place = order[j] if j < len(order) else -1
            if place >= 0:
                home, exit_ = places[place], topo["place_out"][place]
                arrive = at + _SEND + min(14.0, 4.0 + float(np.linalg.norm(home - heart)) / (8.0 * pitch))
                leave = at + _SEND + _DWELL * _SLOT_S
            else:  # no place left for it: it travels straight out of the venue
                home, exit_, arrive, leave = heart, topo["heart_out"], at + _SEND, at + _SEND
            gone = leave + float(np.clip(np.linalg.norm(exit_ - home) / (6.0 * pitch), 8.0, 20.0))
            out.append({"g": g, "at": at, "place": place, "home": home, "exit": exit_, "arrive": arrive, "leave": leave, "gone": gone, "seed": _h01("pair", g)})
        plans[e] = out
    return plans[e]


def _lane(topo: dict[str, Any], lane: int, k: int, period: float, c: np.ndarray, roomy: float) -> tuple:
    """Single ring number k of a lane, as (gate, start, life, centre, radius, tube, pose seed, period of its plane,
    offset, period of the light round it, offset, hue, LEDs in its reach). All of it is fixed for the life of the ring."""
    lanes = topo["lanes"]
    if (lane, k) not in lanes:
        if len(lanes) > 256:
            lanes.clear()
        h = [_h01(f"single{lane}.{i}", k) for i in range(9)]
        pitch, sense = topo["pitch"], 1.0 if h[0] < 0.5 else -1.0
        centre, radius, tube = c + (np.array(h[2:5]) - 0.5) * (8.0 * pitch), (14.0 + 5.0 * h[5]) * roomy * pitch, _SINGLE_TUBE * math.sqrt(roomy) * pitch
        lanes[(lane, k)] = (
            h[8], (k + 0.3 * h[0]) * period, (0.8 + 0.18 * h[1]) * period, centre, radius, tube, 0.03 + h[7],
            sense * _SINGLE_TURN_S / _PHI ** h[6], h[5] * 5.0, sense * (5.0 + 2.5 * h[1]) * roomy, h[2], _SINGLE_HUE + 10.0 * (h[6] - 0.5),
            np.asarray(topo["tree"].query_ball_point(centre, radius + _LUT_END * _FAT * 1.15 * tube), dtype=np.intp),
        )  # fmt: skip
    return lanes[(lane, k)]


def _cast(tt: float, topo: dict[str, Any], singles: float) -> tuple[list[tuple], list[Any], tuple | None]:
    """Every ring alive at tt, the LEDs each one can reach, and the white core of an attempt if one is under way.

    A ring is (centre, radius, tube, pose seed, period of its plane, offset, period of the light round it, offset,
    hue, slide of hue along its tail, magenta, gain, drawn share, evenness of the tail). The two rings of a pair
    share the pose seed, so they share one diameter, and their planes and their lights turn in opposite senses.
    """
    pitch, heart = topo["pitch"], topo["heart"]
    rings: list[tuple] = []
    reach: list[Any] = []
    core = None

    def pair(c: np.ndarray, size: float, tube: float, seed: float, hues: tuple[float, float], idx: Any, full: float, gain: float = 1.0) -> None:
        magenta, green = hues
        period = _TURN_S * _PHI ** (seed - 0.5) if seed else _TURN_S
        # A smaller ring is quicker to go round. The period follows the full size of the ring, not its size now:
        # a period that changed with time would throw the light round the ring.
        around = _ROUND_S * (0.55 + 0.45 * full / _HEART_R)
        rings.append((c, size * pitch, tube * pitch, seed, period, seed * 7.0, around, seed * 11.0, magenta, _MAGENTA_SLIDE, 1, gain, _PAIR_DRAWN, _PAIR_EVEN))
        rings.append((c, size * pitch, tube * pitch, seed, -period / _PHI, seed * 3.0, -around / _PHI, seed * 5.0, green, _GREEN_SLIDE, 0, gain, _PAIR_DRAWN, _PAIR_EVEN))
        reach.extend((idx, idx))

    # ── The pair in the heart, and its attempts ───────────────────────────────────────────────────
    span_s = _EPOCH_SLOTS * _SLOT_S
    e = math.floor(tt / span_s)
    plan = _plan(topo, e - 1) + _plan(topo, e) + _plan(topo, e + 1)[:1]
    size, hue_g, turn = 1.0, plan[-1]["g"], 0.0
    for p in plan:
        age = tt - p["at"]
        if age < _DRAW_S:  # the first attempt still to come: the heart pair has the hues it will send out then
            hue_g = p["g"]
            if age > 0.0:
                size = 1.0 - (1.0 - _SMALL) * _sf(0.0, _DRAW_S, age)
            break
        if age < _ATTEMPT_S:  # hues turn inside the white core, from the pair that leaves to the next one
            hue_g, turn = p["g"], _sf(_DRAW_S, _DRAW_S + _HOLD_S, age)
            size = _SMALL + (1.0 - _SMALL) * _sf(_DRAW_S + _HOLD_S, _ATTEMPT_S, age)  # the mirror of the draw-in
            break
    live = next((p for p in plan if 0.0 < tt - p["at"] < _ATTEMPT_S), None)
    if live is not None:
        age = tt - live["at"]
        white = _sf(_DRAW_S - 1.0, _DRAW_S, age) * (1.0 - _sf(_DRAW_S + _HOLD_S, _DRAW_S + _HOLD_S + 1.0, age))
        if white > 0.0:
            core = (heart, _CORE * pitch * (0.6 + 0.4 * white), white)
    a, b = _pair_hues(hue_g), _pair_hues(hue_g + 1)
    hues = (a[0] + (b[0] - a[0]) * turn, a[1] + (b[1] - a[1]) * turn)
    pair(heart, _HEART_R * size, _HEART_TUBE * (1.0 + 0.4 * (1.0 - size)), 0.0, hues, topo["heart_idx"], _HEART_R)

    # ── The pairs that were sent out: on the way to their place, at home there, or on the way out ──
    busy: dict[int, list[tuple[float, float]]] = {}
    for p in plan:
        age = tt - p["at"] - _SEND
        if p["place"] >= 0:
            busy.setdefault(p["place"], []).append((p["arrive"] - 8.0, p["gone"]))
        if age <= 0.0 or tt >= p["gone"]:
            continue
        grow = _sf(0.0, 6.0, age)
        roomy = topo["roomy"][p["place"]] if p["place"] >= 0 else 1.0
        scale = _HEART_R * _SMALL + (_PLACE_R * roomy - _HEART_R * _SMALL) * grow
        tube = _HEART_TUBE * 1.4 + (_PLACE_TUBE * math.sqrt(roomy) - _HEART_TUBE * 1.4) * grow
        placed = p["place"] >= 0
        if tt < p["arrive"]:
            c, idx = heart + (p["home"] - heart) * _sf(p["at"] + _SEND, p["arrive"], tt), topo["place_in_idx"][p["place"]]
        elif tt < p["leave"]:
            c, idx = p["home"], topo["place_idx"][p["place"]]
        else:  # it gathers speed from rest and is still moving when it passes the last LED
            c = p["home"] + (p["exit"] - p["home"]) * ((tt - p["leave"]) / (p["gone"] - p["leave"])) ** 2
            idx = topo["place_out_idx"][p["place"]] if placed else topo["all"]
        pair(c, scale, tube, 0.05 + 0.9 * p["seed"], _pair_hues(p["g"]), idx, _PLACE_R * roomy, _sf(0.0, 0.8, age))

    # ── Single rings: at each place no pair has taken yet, and at sites all over the venue ──────────
    limit = min(1.0, 1.3 * singles)

    def single(lane: int, period: float, c: np.ndarray, place: int, roomy: float) -> None:
        k = math.floor(tt / period)
        for kk in (k - 1, k):
            gate, start, life, centre, radius, tube, seed, turn, turn0, around, around0, hue, idx = _lane(topo, lane, kk, period, c, roomy)
            age = tt - start
            if gate >= limit or not 0.0 < age < life or any(lo < start + life and start < hi for lo, hi in busy.get(place, ())):
                continue
            # It draws itself in one trip of its light, glows whole, and fades where it stands. Its size never changes.
            drawn = min(1.1, 0.04 + age / abs(around))
            fade = _sf(0.0, 1.5, age) * (1.0 - _sf(life - 3.5, life, age))
            rings.append((centre, radius, tube, seed, turn, turn0, around, around0, hue, _SINGLE_SLIDE, 0, fade, drawn, 0.45 + 0.25 * _sf(0.9, 1.1, drawn)))
            reach.append(idx)

    for s in range(len(topo["places"])):
        single(s, 21.0 * _PHI ** math.fmod(s / _PHI, 1.0), topo["places"][s], s, topo["roomy"][s])
    for i in range(len(topo["roam"])):
        single(100 + i, 21.0 * _PHI ** math.fmod(i / _PHI, 1.0), topo["roam"][i], topo["roam_place"][i], topo["roam_roomy"][i])
    return rings, reach, core


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Twin Rings onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    singles = float(np.clip(params.get("singles", DEFAULTS["singles"]), 0.0, 1.5))
    halo = float(np.clip(params.get("halo", DEFAULTS["halo"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))

    topo = _LIVE.get("topo")
    if topo is None or topo["ref"] is not xyz:  # the engine passes one array per scene, so hashing every frame is waste
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
        if topo is None or topo["key"] != key:
            topo = _LIVE["topo"] = _build(pts, key)
        topo["ref"] = xyz
    rings, reach, core = _cast(tt, topo, singles)
    if _LIVE.get("halo") != halo:  # the halo slider draws the part of the profile outside the line in or out
        stretch = _LUT_X + np.maximum(_LUT_X - 1.0, 0.0) * (1.0 / min(1.0, 0.4 + halo) - 1.0)
        _LIVE.update(halo=halo, level=np.interp(stretch, _X, _LEVEL_Y, right=0.0).astype(np.float32))
    level_of = _LIVE["level"]

    # ── Pose of every ring: its plane turns about a diameter, and that diameter itself wanders ─────
    num = np.array([h[1:] for h in rings])  # radius, tube, seed, plane period, offset, round period, offset, hue, slide, magenta, gain, drawn, even
    seed = num[:, 2]
    lean = _TWO_PI * np.mod(tt / (89.0 * _PHI**seed) + 5.0 * seed, 1.0)
    tilt = 1.3 + 2.1 * seed + 0.6 * np.sin(_TWO_PI * np.mod(tt / (144.0 * _PHI**seed) + 3.0 * seed, 1.0))
    spin = _TWO_PI * np.mod(tt / num[:, 3] + num[:, 4], 1.0)
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, tide, glint = params.get("_music_tail", (0.0, 0.0, 0.0))
    # Both rings hinge on the same diameter as their heads surge in opposite directions.
    tilt += 0.34 * swell
    spin += 0.18 * (swell - tide)
    sl, cl, st, ct, ss_, cs = np.sin(lean), np.cos(lean), np.sin(tilt), np.cos(tilt), np.sin(spin), np.cos(spin)
    e1, e2 = np.stack([cl, 0.0 * cl, -sl], axis=-1), np.stack([ct * sl, -st, ct * cl], axis=-1)
    axis = np.stack([st * sl, ct, st * cl], axis=-1)  # the diameter the plane turns about
    across = cs[:, None] * e2 - ss_[:, None] * e1  # the diameter at right angles to it
    # One row for each number of a ring, so every step below works on plain runs of float32.
    centres, radius, tube = np.array([h[0] for h in rings]), num[:, 0], num[:, 1]
    going = _TWO_PI * np.mod(tt / num[:, 5] + num[:, 6], 1.0)  # where the head is, as an angle from the diameter
    sense = np.sign(num[:, 5])
    # The returning head answers a fraction later, and each leaves a longer trail.
    push = np.where(sense > 0.0, beat, 0.35 * beat + 0.65 * echo)
    going += sense * (0.36 * push + 0.15 * treble)
    num[:, 11] *= 1.0 + 0.18 * echo + 0.10 * glint
    cg, sg = np.cos(going)[:, None], np.sin(going)[:, None]
    per = np.empty((27, len(rings)), dtype=np.float32)
    per[0:3] = centres.T
    per[3:6] = axis.T
    per[6:9] = across.T
    per[9] = radius
    per[10] = np.square(_LUT_END * _LINE * tube)
    per[11:14] = (centres + radius[:, None] * (cg * axis + sg * across)).T
    per[14] = np.square(_LUT_END * _FAT * _DRAWN_OUT * tube)
    per[15:24] = (tube, going, sense / _TWO_PI, num[:, 11], num[:, 12], num[:, 10], num[:, 7], num[:, 8], _ss(1.0, 2.6, radius / tube))
    per[24:27] = (sense[:, None] * (cg * across - sg * axis)).T  # the way the head goes

    # ── One pass over every (ring, LED that the ring can reach) ──────────────────────────────────
    sig = tuple(id(a) for a in reach)
    cast = topo["cast"]
    if cast.get("sig") != sig:
        idx = np.concatenate(reach)
        counts = [len(a) for a in reach]
        cast.update(sig=sig, keep=reach, idx=idx, counts=counts, ends=np.cumsum(counts), xyz=[c[idx] for c in topo["xyz"]])
    px, py, pz = cast["xyz"]
    e = np.repeat(per[:15], cast["counts"], axis=1)
    dx, dy, dz = px - e[0], py - e[1], pz - e[2]
    u = dx * e[3] + dy * e[4] + dz * e[5]
    v = dx * e[6] + dy * e[7] + dz * e[8]
    rho = np.sqrt(u * u + v * v)
    q2 = dx * dx + dy * dy + dz * dz + e[9] * (e[9] - rho - rho)  # squared distance to the circle of the ring
    hx, hy, hz = px - e[11], py - e[12], pz - e[13]
    h2 = hx * hx + hy * hy + hz * hz  # squared distance to the head
    live = np.flatnonzero((q2 < e[10]) | (h2 < e[14]))
    leds = cast["idx"][live]
    # The LEDs of a ring lie in one run, so each number of a ring is repeated along its run. (1-D index and
    # repeat are several times quicker here than take.)
    e = np.repeat(per[15:], np.diff(np.searchsorted(live, cast["ends"]), prepend=0), axis=1)
    tube, head_at, sense, drawn, even, gain, hue0, slide, tail_gain = e[:9]
    # The head: a ball wider than the gap between strands, round in front and drawn out behind. It is measured
    # from a point, not along the ring, so it stays whole when the ring draws in to its centre.
    par = hx[live] * e[9] + hy[live] * e[10] + hz[live] * e[11]
    h2 = h2[live] - np.float32(_DRAWN) * np.square(np.minimum(par, np.float32(0.0)))
    ih = np.minimum(np.sqrt(np.maximum(h2, np.float32(0.0))) / (np.float32(_FAT) * tube) * _LUT_SCALE, np.float32(_LUT_N - 1)).astype(np.intp)
    head = level_of[ih]
    # The tail follows the circle itself and thins out over the drawn share of the loop.
    behind = np.mod((head_at - np.arctan2(v[live], u[live])) * sense, np.float32(1.0))
    _, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    run = np.minimum(behind / drawn, np.float32(1.0))
    run -= run * (1.0 - run) * np.float32(0.14 * mid)
    it = np.minimum(np.sqrt(np.maximum(q2[live], np.float32(0.0))) / (np.float32(_LINE) * tube) * _LUT_SCALE, np.float32(_LUT_N - 1)).astype(np.intp)
    tail = level_of[it] * ((np.float32(1.0) - run) * (np.float32(1.0) - even) + even)
    tail *= np.clip((drawn - behind) * np.float32(5.0), 0.0, 1.0) * tail_gain * np.float32(_TAIL)
    level = np.maximum(head, tail) * gain
    # Hue turns toward the rim of a light and along the tail, so a thin part is never a dim copy of the head.
    turned = np.maximum(_SLIDE[it], (run - np.float32(0.35)).clip(0.0, None) * np.float32(1.0 / 0.65))
    share = head / (head + tail + np.float32(1e-6))  # how much of the light here is the head's
    hue = hue0 + slide * (turned + (_SLIDE[ih] - turned) * share)
    tint = (hue * np.float32(2.0)).astype(np.intp) % 720
    # Where two lights overlap, the stronger one shows. Two hues never add, so none turns pale.
    # Where two lights are equally strong, both give way and the night shows between them as a seam.
    weight = np.square(level) * level + np.float32(1e-12)  # a higher power makes seams that step at 28 fps
    total = np.maximum(np.bincount(leds, weight, n), 1e-30)
    strength = np.bincount(leds, weight * level, n) * np.square(np.bincount(leds, weight * weight, n) / total) / (total * total * total)
    night = _NIGHT
    out = np.empty((n, 3), dtype=np.float32)
    for c in range(3):
        out[:, c] = night[c] + (np.bincount(leds, _VIVID_T[c][tint] * weight, n) / total - night[c]) * strength
    if core is not None:  # the white core of an attempt: full drive in a small ball, and nothing outside it
        idx = topo["heart_idx"]
        d = np.linalg.norm(topo["pts"][idx] - core[0].astype(np.float32), axis=1) / np.float32(core[1])
        w = (_ss(1.25, 0.8, d) * np.float32(core[2]))[:, None]
        out[idx] = out[idx] * (1.0 - w) + _WHITE * w

    out = (out - night) * topo["gain255"] + night * np.float32(255.0)
    # The light of the whole venue is held level while the number of rings changes. The hold is gentle and bounded.
    level_now = float(out.mean())
    out = np.minimum(out * np.float32(float(np.clip((_HELD * topo["even"] / max(1e-3, level_now)) ** 0.7, 0.8, 1.25)) ** topo["hold"]), np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
