"""The Tenth Problem: searches through the fractions, and the sea of those that never end.

Source: github.com/openai/math, family 004, "Hilbert's tenth problem over the rational numbers"
(manuscript of 2026-10-06, machine-written and not checked by anyone outside OpenAI).
Claim: no algorithm decides whether a polynomial with integer coefficients has a zero in the rationals.
The set of solvable equations has the Turing degree of the halting problem, even at degree four.

What that unlocks, if it holds. A search through the fractions in order of height finds a solution when
one exists. Until this result nobody knew if the other case could always be detected. It cannot: no
solver and no fixed method of proof sorts every equation, so some searches run for ever and nobody can
tell beforehand which. The result is a limit, and it stays inside mathematics and computing. It gives no
definition of the integers inside the rationals.

What each part of the picture is:

  * A globe is one search. It is a large ball of colour round a real place in the venue, with a hot core
    and a bright rim at the height now being tried. Its radius is the height the search has reached, and
    it grows as the cube root of time (0.2 units in the first second, 0.4 by eight seconds), because each
    new height costs more candidates than the one before. Wide pulses leave its centre one after another
    and weaken as they travel: each is one more pass through the candidates.
  * Every globe ends in one of three ways, within about 40 s. Nothing about a young globe shows which.
      - Halted. The surface of the globe touches a witness, a solution. A coral-white star lights at
        that place with its pearl line, the globe stops growing at once, and calm spreads through it from
        the star: it holds still, its own hue raised toward white, then thins away where it stands. The
        witness is a thing the search touches, not a point it falls into.
      - Refuted. A proof that no solution exists. The globe pales to ice from its rim inward and shrinks away.
      - Endless. Once it is older than any age at which a fate can strike, the globe lets go, spreads over
        the site and sinks, in hue and in drive, into the sea.
  * The sea is every search that never ended: the nested interiors of the endless globes, the newest on
    top. It lies under everything, dark and deep, and slow swells still run through it. Before the
    theorem one could hope that the third fate was empty.
  * A star carries pearls along its own wire at 1, 4, 9, 16 and 25 LEDs each way, each three LEDs wide,
    on a line of wire that glows at 40%. They are the multiples nP of the proof's rank-one elliptic
    point, whose heights grow as n squared: the ladder by which the proof finds whole numbers among the
    fractions. Star and pearl line hold for 30 s, longer than the globe that found them.

Colour, in OKLab hue and linear light (the controllers run with gamma off):

  * The sea lies between deep blue-green and indigo (OKLab hue 215 to 270 degrees) at 12% of a globe's
    drive, so a globe stands on it as a lit body on dark water. Each search has its own sea hue, a
    rotation by 1 / phi^3 further across that arc, so each endless search leaves a sea a little bluer or
    greener than the one it covers.
  * A new search takes emerald (140) or rose (352), whichever stands farther from its sea hue: 110 to 140
    degrees away. It turns back to the sea hue only as it lets go and floods, so hue means "still a
    question of its own", and a search joins the sea by rotation, never through grey.
  * Inside a globe the hue leans a few degrees from centre to rim, and the crest of a pulse leans 20
    degrees toward the sea, so a globe is never one flat colour.
  * The witness takes coral-white at full drive, on the star, its pearls and its line. Certainty is the
    one colour the open sea never reaches. A refutation pales to ice, so it reads as cold, not as found.

The golden ratio: the sea's hue rotation, the order in which births visit the sites (a rotation by 1 / phi, so
each birth lands far from the last), and the pulse periods of the globes (powers of phi between 0 and 1
times the base period, so no two globes stay in step). The fates follow a rotation by sqrt(2), the
number that generates the field Q(sqrt 2) over which the proof's elliptic curve is defined.

Scan data: stars and births use only LEDs that the scan measured with above-median confidence, because
a pearl ladder drawn on badly placed LEDs would lose its shape. Without scan data every LED qualifies.

Nothing loops. The clock is wall time. Each globe takes its birth time, place, fate and reach from its
unbounded number.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import math
import sys
import time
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

NAME = "The Tenth Problem"
DESCRIPTION = (
    "Globes of light grow among the wires, each one a search through the fractions. One stops and glows when it "
    "touches a coral-white star with a trail of pearls, one pales and shrinks away, and one grows until it is the "
    "colour of the whole place. Nobody can tell beforehand which, and that is the theorem."
)
DEFAULTS = {
    "speed": 1.0,
    "pulse": 0.6,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_SITES = 55  # places where a search can start or a witness can sit
_SLOT_S = 13.0  # one birth per slot
_GROW = 0.2  # radius after one second, in venue units
_REACH = (0.3, 0.7)  # radius at which a fate strikes, in venue units
_OPEN_S = (_REACH[1] / _GROW) ** 3  # a search older than this has met no fate
_FLOOD_V = 0.03  # speed at which an endless search then spreads over the site, venue units a second
_HOLD_S = 13.0  # a halted globe stands this long
_FADE_S = 8.0  # and takes this long to thin away
_SHRINK_S = 7.0  # a refuted globe takes this long to pale and shrink away
_STAR_S = 38.0  # a star and its pearl line hold 30 s, then fade over 8 s
_STAR_BACK = int((1.1**3 * _OPEN_S + _STAR_S) / _SLOT_S) + 3  # births that can still have a star lit
_PULSE_S = 2.2  # shortest time between two pulses of a search
_PULSE_V = 0.22  # a pulse travels this many venue units a second
_PULSE_HUE = 20.0  # and its crest leans this many degrees toward the sea in hue
_LUT = 128
_FLOOR255 = 12.0  # the least an LED shows, on its brightest channel
# The clock and the venue's tables live here, not in ctx.state, which Studio clears whenever a controller drops.
_LIVE: dict[str, Any] = {}

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB: the most saturated light at each hue.

    Hues lighter than `lightness` are driven lower, so yellow and green do not outshine blue and red.
    Blue and violet, the darkest hues, take a little white so that an LED in them does not look unlit.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]
    rgb += (1.0 - rgb) * (0.6 * np.maximum(0.0, 0.62 - lab[:, 0]))[:, None]
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.86).astype(np.float32)
_SEA = (215.0, 270.0)  # OKLab hue of the sea: deep blue-green to indigo
_SEA_LV = 0.12  # drive of the sea against a globe's core
_YOUNG = (140.0, 352.0)  # a new search takes emerald or rose, whichever stands farther from its sea hue
_CORAL = np.array([1.0, 0.58, 0.48], dtype=np.float32)  # the witness: the sea's complement near white
_ICE = np.array([0.52, 0.87, 0.84], dtype=np.float32)  # a refutation: the sea hue raised to near white


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _s1(a: float, b: float, x: float) -> float:
    """Smooth step for one number (the array version costs microseconds per call)."""
    u = min(1.0, max(0.0, (x - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


# Shape of a globe along its radius, u = 0 at the centre and 1 at the surface.
_U = np.arange(_LUT) / (_LUT - 1.0)
_RIM = _ss(0.66, 0.84, _U).astype(np.float32)  # the height now being tried
_CORE = np.square(1.0 - _U).astype(np.float32)  # a young search is brightest where it started
_HUE_IN = ((-10.0 * (1.0 - _U) + 8.0 * _RIM) * 2.0).astype(np.float32)  # hue in table steps: a step ahead at the rim
_U32 = _U.astype(np.float32)


@functools.lru_cache(maxsize=512)
def _edge(zone_q: int) -> np.ndarray:
    """Cover of a globe along its radius: 1 inside, down to 0 at the surface over `zone_q` / 400 of the radius."""
    return _ss(1.0, 1.0 - zone_q / 400.0, _U32).astype(np.float32)


@functools.lru_cache(maxsize=4096)
def _h01(tag: str, k: int) -> float:
    """Hash of a globe number to [0, 1). The number is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


@functools.lru_cache(maxsize=1024)
def _search(k: int) -> tuple[float, int, float, float]:
    """Globe k as (birth time, fate, sea hue in degrees, reach). Fate 0 is halted, 1 refuted, 2 endless."""
    # Fates follow a rotation by sqrt(2) with a hashed offset, so no fate stays away for long.
    fate = math.fmod(k * (math.sqrt(2.0) - 1.0) + 0.3 * _h01("fate", k), 1.0)
    # The sea hue moves across its arc by a rotation of 1 / phi^3 a birth, so each endless search leaves a
    # sea a little bluer or greener than the one below it, and the young hue it starts from changes with it.
    hue = _SEA[0] + (_SEA[1] - _SEA[0]) * (math.fmod(k / _PHI**3, 1.0) % 1.0)
    return (k + 0.1 + 0.8 * _h01("born", k)) * _SLOT_S, 0 if fate < 0.40 else 1 if fate < 0.68 else 2, hue, _REACH[0] + (_REACH[1] - _REACH[0]) * _h01("reach", k)


def _chains(n: int, pts: np.ndarray, pitch: float, ctx: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The wires: LED order along them, each LED's place in that order, and the wire piece each place belongs to."""
    cids = getattr(ctx, "controller_ids", None)
    lidx = getattr(ctx, "led_indices", None)
    if cids is not None and lidx is not None and len(cids) == n and len(lidx) == n:
        code = np.unique(np.asarray(cids, dtype=object).astype(str), return_inverse=True)[1]
        lidx = np.asarray(lidx, dtype=np.int64)
        order = np.lexsort((lidx, code))
        same = (np.diff(code[order]) == 0) & (np.diff(lidx[order]) <= 2)
    else:
        order = np.arange(n)
        same = np.ones(max(0, n - 1), dtype=bool)
    near = np.linalg.norm(np.diff(pts[order], axis=0), axis=1) <= 4.0 * pitch
    piece = np.concatenate([[0], np.cumsum(~(same & near))])
    place = np.empty(n, dtype=np.intp)
    place[order] = np.arange(n)
    return order, place, piece


def _build_topology(pts: np.ndarray, key: tuple, ctx: Any, extras: dict[str, Any]) -> dict[str, Any]:
    n = len(pts)
    p64 = pts.astype(np.float64)
    tree = cKDTree(p64)
    near = tree.query(p64, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    centre = np.median(p64, axis=0)
    # One venue unit: 1.22 times the median distance to the centre (1.0 on the venue this mode was made for).
    unit = max(1.22 * float(np.median(np.linalg.norm(p64 - centre, axis=1))), 8.0 * pitch)

    # Sites by farthest-point choice among the well-measured LEDs, so they spread over the whole venue.
    conf = np.asarray(extras["confidence"], dtype=np.float64)
    good = np.asarray(extras["measured"], dtype=bool) & (conf >= np.median(conf))
    count = min(_SITES, n)
    if int(good.sum()) < count:
        good = np.ones(n, dtype=bool)
    sites = [int(np.argmin(np.where(good, np.linalg.norm(p64 - centre, axis=1), np.inf)))]
    gap = np.linalg.norm(p64 - p64[sites[0]], axis=1)
    while len(sites) < count:
        sites.append(int(np.argmax(np.where(good, gap, -1.0))))
        gap = np.minimum(gap, np.linalg.norm(p64 - p64[sites[-1]], axis=1))
    sites_a = np.array(sites)
    dist = (np.linalg.norm(p64[None, :, :] - p64[sites_a][:, None, :], axis=2) / unit).astype(np.float32)
    order = np.argsort(dist, axis=1)
    weight = (dist < 0.35).sum(axis=1).astype(np.float64)

    # A star and its pearls: the LEDs round the site, and the LEDs 1, 4, 9, 16 and 25 places along its wire.
    chain, place, piece = _chains(n, p64, pitch, ctx)
    # Each pearl is three LEDs wide so it reads at a distance, and the wire between the pearls glows at
    # 40% so the ladder reads as one line.
    marks = []  # per site: LEDs, for each its rung number (0 for the star itself), and its drive
    for s in sites:
        leds = {int(j): (0.0, 1.0) for j in tree.query_ball_point(p64[s], 2.8 * pitch)}
        for m in range(1, 6):
            for j in (place[s] - m * m, place[s] + m * m):
                for w in ((0,) if m == 1 else (-1, 0, 1)):
                    if 0 <= j + w < n and piece[j + w] == piece[place[s]]:
                        leds.setdefault(int(chain[j + w]), (float(m), 1.0))
        for off in range(-25, 26):
            j = place[s] + off
            if 0 <= j < n and piece[j] == piece[place[s]]:
                leds.setdefault(int(chain[j]), (math.sqrt(abs(off)), 0.4))
        rung, drive = zip(*leds.values())
        marks.append((np.array(list(leds), dtype=np.intp), np.array(rung, dtype=np.float32), np.array(drive, dtype=np.float32)))

    counts = np.asarray(tree.query_ball_point(p64, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    return {
        "key": key,
        "dist": dist,
        "order": order,
        "sorted": np.take_along_axis(dist, order, axis=1),
        "between": dist[:, sites_a].astype(np.float64),  # site to site
        # Births fall where the LEDs are: each site weighs as the LEDs within 0.35 units of it.
        "share": np.cumsum(weight) / weight.sum(),
        "marks": marks,
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0))[:, None],
        "fates": {},  # where each globe meets its fate, by globe number
    }


def _topology(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    n = len(xyz)
    cids, lidx = getattr(ctx, "controller_ids", None), getattr(ctx, "led_indices", None)
    live = _LIVE.get("topo")
    now = time.monotonic()
    # The engine passes the same arrays every frame, so hashing them each time is waste. The scan data is
    # looked at once a second, because it arrives a few seconds after Studio starts.
    if live is not None and live["refs"][0] is xyz and live["refs"][1] is cids and live["refs"][2] is lidx and now - live["seen"] < 1.0:
        return live
    extras = _EXTRAS.scene_extras(ctx)
    if len(extras["confidence"]) != n:  # no context, or one for another array: neutral scan data
        extras = _EXTRAS.scene_extras(type("Bare", (), {"xyz": xyz})())
    refs = (xyz, cids, lidx)
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    wires = hashlib.blake2b(digest_size=8)
    if cids is not None and lidx is not None and len(cids) == n and len(lidx) == n:
        wires.update("|".join(map(str, cids)).encode())
        wires.update(np.ascontiguousarray(lidx, dtype=np.int64).tobytes())
    key = (hashlib.blake2b(pts.tobytes(), digest_size=8).digest(), wires.digest(), extras["token"])
    if live is None or live["key"] != key:
        live = _LIVE["topo"] = _build_topology(pts, key, ctx, extras)
    live["refs"], live["seen"] = refs, now
    return live


def _place(topo: dict[str, Any], k: int, reach: float) -> tuple[int, int, float]:
    """Globe k's birth site, the site where its fate waits, and the distance between the two.

    Births visit the sites by a rotation of 1 / phi, so each lands far from the last. The witness, or the
    refutation, waits at the site whose distance from the birth is nearest the globe's reach.
    """
    hit = topo["fates"].get(k)
    if hit is None:
        share, between = topo["share"], topo["between"]
        site = min(len(share) - 1, int(np.searchsorted(share, math.fmod(k / _PHI, 1.0) % 1.0)))
        gaps = np.abs(between[site] - reach)
        gaps[site] = np.inf
        at = int(np.argmin(gaps))
        if len(topo["fates"]) > 512:
            topo["fates"].clear()
        # A fate that waits much farther off than the reach is never met while its globe can be seen.
        stop = float(between[site, at])
        hit = topo["fates"][k] = (site, at, stop if at != site and stop <= 1.1 * _REACH[1] else math.inf)
    return hit


@functools.lru_cache(maxsize=64)
def _ramp(hue: float) -> np.ndarray:
    """Colours of a globe of this hue along its radius, at full drive."""
    return _VIVID.take((np.float32(hue * 2.0 + 1440.0) + _HUE_IN).astype(np.intp) % 720, axis=0)


def _table(hue: float, radius: float, zone: float, fade: float, old: float, beat: float, wave: float, calm: float = 0.0, pale: float = 0.0, lag: float = 0.0) -> np.ndarray:
    """One globe along its radius: columns red, green, blue and cover, the colours already times the cover.

    `beat` is the phase of the globe's pulses and `wave` the distance between two of them, or 0 for none.
    `calm` 1 is a halted globe (no pulses), `pale` is how far a refuted globe has paled from its rim
    inward, `fade` scales the cover, and `old` runs from 0 for a young globe to 1 for the sea.
    """
    colour = _ramp(hue)
    if calm >= 1.0:
        level = np.float32(0.9) + np.float32(0.1) * _U32  # clear and still
        # and lit from within: its own hue raised toward white at the core. Coral stays the witness's alone.
        colour = colour + (np.float32(1.0) - colour) * (np.float32(0.1) + np.float32(0.35) * (np.float32(1.0) - _U32))[:, None]
    else:
        # A young search: a hot core, a body, and a bright rim at the height now tried. The sea: a low glow.
        level = np.float32(_SEA_LV * old) + (np.float32(0.18) + np.float32(0.55) * _CORE + np.float32(0.35) * _RIM) * np.float32(1.0 - old)
        if wave > 0.0:
            # Pulses leave the centre one after another and weaken as they travel: the search runs through
            # its candidates again and again, and each pass is one more height tried. A crest is brighter
            # and leans toward the sea in hue. In the sea the pulses keep a trace, so the dark far parts of
            # the site show that it still searches.
            away = _U32 * np.float32(radius)
            # Stretch the wave as the core answers first and the rim catches up.
            spatial = np.float32(math.pi / wave) - np.float32(math.pi * lag / radius)
            crest = np.square(np.sin(away * spatial - np.float32(math.pi * beat)))
            crest = crest * np.maximum(np.exp(away * np.float32(-1.0 / (0.6 + 0.6 * old))), np.float32(old))
            level = np.minimum(level + crest * np.float32(0.75 * (1.0 - old) + 0.1 * old), np.float32(1.0))
            lean = 1.0 if hue % 360.0 < 242.5 else -1.0
            colour = _VIVID.take((np.float32(hue * 2.0 + 1440.0) + _HUE_IN + crest * np.float32(2.0 * lean * _PULSE_HUE * (1.0 - 0.75 * old))).astype(np.intp) % 720, axis=0)
    out = np.empty((_LUT, 4), dtype=np.float32)
    out[:, :3] = colour * level[:, None]
    if pale > 0.0:
        out[:, :3] += (_ICE - out[:, :3]) * (0.55 * _ss(1.0 - 1.3 * pale, 1.3 - 1.3 * pale, _U32))[:, None]
    out[:, 3] = _edge(int(zone * 400.0)) * np.float32(fade)
    out[:, :3] *= out[:, 3:4]
    return out


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render The Tenth Problem onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    pulse = float(np.clip(params.get("pulse", DEFAULTS["pulse"]), 0.0, 1.5))
    kick, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, tide, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))
    topo = _topology(xyz, ctx)
    dist, order, near = topo["dist"], topo["order"], topo["sorted"]

    # ── Walk back from the newest globe. Each LED shows the newest globe that holds it, so the walk paints
    # front to back and stops when no LED is left open. The globes it ends on are the sea ──
    rgb = np.zeros((n, 3), dtype=np.float32)
    left = np.ones(n, dtype=np.float32)  # how much of each LED is still open to older globes
    todo = None  # the LEDs still open, once that is not all of them
    k = math.floor(tt / _SLOT_S)
    for back in range(2000):  # shortcut: gives up after 2000 births with no endless globe old enough to cover the site
        born, fate, hue, reach = _search(k - back)
        age = tt - born
        if age <= 0.0:
            continue
        # A new search stands far from the sea in hue and turns back to it, by rotation, as it ages (on 0.5
        # degree steps, the resolution of the colour table, so the tables can be cached). The turn ends as an
        # endless search lets go, so it sinks into the sea in hue and in drive as it floods.
        turn = _s1(0.6 * _OPEN_S, _OPEN_S + 20.0, age)
        gaps = [(y - hue + 180.0) % 360.0 - 180.0 for y in _YOUNG]
        offset = max(gaps, key=abs)
        hue = (round(2.0 * (hue + offset * (1.0 - turn))) / 2.0) % 360.0
        site, at, stop = _place(topo, k - back, reach)
        # Radius: the cube-root law of the search. An endless one lets go once no fate can still strike, and
        # floods the whole site.
        radius = _GROW * age ** (1.0 / 3.0)
        if fate == 2 and age > _OPEN_S:
            radius += _FLOOD_V * (age - _OPEN_S)
        fade = _s1(0.0, 2.0, age)  # a birth swells from nothing
        calm = pale = 0.0
        edge = 0.05  # the surface is soft over this distance
        wash = None
        if fate < 2:
            since = age - (stop / _GROW) ** 3
            if since > 0.0:
                if fate == 0:
                    if since >= _HOLD_S + _FADE_S:
                        continue
                    radius, calm = stop, 1.0
                    if since < 2.0 * stop / 0.35 + 0.5:
                        wash = (at, since)
                    fade *= 1.0 - _s1(_HOLD_S, _HOLD_S + _FADE_S, since)
                else:
                    if since >= _SHRINK_S:
                        continue
                    pale = min(1.0, since / 2.5)
                    edge += 0.04 * _s1(0.0, 1.0, since)  # a shrinking surface moves faster, so it is wider
                    radius = stop * (1.0 - _s1(1.0, _SHRINK_S, since))
                    fade *= 1.0 - _s1(_SHRINK_S - 1.0, _SHRINK_S, since)
        # Swells widen the soft edge inward without moving a globe past its stopping point.
        edge *= 1.0 + 0.5 * swell + 0.4 * tide
        radius = max(radius, 1e-6)
        zone = min(0.6, max(0.10, edge / radius))
        # Pulse periods of the globes stand in golden-ratio powers to each other, so no two stay in step.
        every = _PULSE_S * _PHI ** (math.fmod((k - back) / _PHI, 1.0) % 1.0)
        phase = math.fmod(tt / every, 1.0) + 0.24 * kick + 0.11 * treble
        args = (hue, radius, zone, fade, turn, phase, _PULSE_V * every * min(1.0, pulse / 0.6) if pulse > 0.01 else 0.0)
        scale = np.float32((_LUT - 1.0) / radius)
        m = int(near[site].searchsorted(np.float32(radius)))
        if todo is None or m < len(todo):  # a small globe: its LEDs come sorted by distance
            idx, d = order[site, :m], near[site, :m]
            if todo is not None:
                keep = left.take(idx) > 0.004
                idx, d = idx[keep], d[keep]
        else:
            d = dist[site].take(todo)
            inside = d < np.float32(radius)
            idx, d = todo[inside], d[inside]
        if len(idx) == 0:
            continue
        along = d * scale
        ui = along.astype(np.intp)
        lag = 0.24 * (echo - kick)
        table = _table(*args, calm, pale, lag)
        got = table.take(ui, axis=0)
        if radius > 1.0:
            # A wide globe has few table entries for each pulse, so an LED would jump from one entry to the
            # next as the globe grows past it. Its LEDs take a blend of the two nearest entries.
            got += (table.take(np.minimum(ui + 1, _LUT - 1), axis=0) - got) * (along - ui)[:, None]
        if wash is not None:
            # Calm spreads through a halted globe from its star. Ahead of it the globe still searches.
            ahead = _table(*args, lag=lag).take(ui, axis=0)
            got += (ahead - got) * _ss(0.0, 0.16, dist[wash[0]].take(idx) - np.float32(0.35 * wash[1] - 0.16))[:, None]
        open_ = left.take(idx)
        rgb[idx] += got[:, :3] * open_[:, None]
        left[idx] = open_ * (1.0 - got[:, 3])
        if todo is not None or len(idx) * 8 > n:
            todo = np.flatnonzero(left > 0.004) if todo is None else todo[left.take(todo) > 0.004]
            if len(todo) == 0:
                break
    # ── Stars and their pearl lines: coral-white at full drive. The pearls come one rung at a time.
    # A star outlives its globe, so this loop does not depend on how far back the walk above went ──
    marks, sinces = [], []
    for back in range(_STAR_BACK):
        born, fate, _, reach = _search(k - back)
        if fate != 0:
            continue
        _, at, stop = _place(topo, k - back, reach)
        since = tt - born - (stop / _GROW) ** 3
        if 0.0 < since < _STAR_S:
            marks.append(topo["marks"][at])
            sinces.append(since)
    _, _, high = params.get("_audio", (0.0, 0.0, 0.0))
    breath = np.float32(0.88 + 0.12 * math.sin(2.0 * math.pi * math.fmod(tt / (_PULSE_S * _PHI), 1.0)))
    breath += (np.float32(1.0) - breath) * np.float32(0.25 * high)
    # Two stars can stand at one site. Each lays its light over what is there, the older first, so a new
    # star brightens shared LEDs only as fast as its own envelope rises.
    for (led, rung, drive), since in zip(marks[::-1], sinces[::-1]):
        e = _ss(0.0, 0.7, np.float32(since) - np.float32(0.7) * rung) * np.float32(1.0 - _s1(_STAR_S - 8.0, _STAR_S, since))
        e = np.where(rung == 0.0, e * breath, e)
        rgb[led] += (_CORAL * drive[:, None] - rgb[led]) * e[:, None]

    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # No strand goes out: the dimmest channel set of an LED is raised to a low glow, keeping its hue.
    peak = out.max(axis=1, keepdims=True)
    out *= np.maximum(np.float32(1.0), np.float32(_FLOOR255) / np.maximum(peak, np.float32(1e-3)))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
