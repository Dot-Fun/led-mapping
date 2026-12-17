"""Thompson's Doubling: a living disc of rings divides in two across the whole venue, and the far copy is swallowed.

Source: github.com/openai/math, family 248, "Thompson's group F is nonamenable" (OpenAI, 2026-09-23, with a
Lean-checked statement, read as raw research data). F is the group of all ways to stretch and squeeze a line
segment in pieces, by factors of two only, with breaks at dyadic points.

What the result unlocks, if the manuscript holds. Since 1979 nobody knew whether F can be fairly averaged
(whether it is amenable). The paper says it cannot: every finite set of its elements loses a fixed share of
itself at its edge. By a 1929 theorem of Tarski a group with no fair average has the doubling paradox: it can
be cut into finitely many pieces and put back together, with its own moves, as two full copies of itself.
So the paradox already lives in the halving and doubling of a line segment. This stays inside mathematics.
No engineering use follows from it, and this mode claims none.

What each part of the light is. The unit of the picture is a whole strand: the strands hang straight, every
quantity depends only on where a strand stands in plan, so each strand takes one colour from top to bottom.

  * The line segment is the distance from a source point, out to a rim about 1.2 units away, so one segment
    spans the whole forest in every direction. Its pieces are rings of whole strands round the source, about a
    sixth of a unit wide, and they lie on the tent, the stairs and the ground outlines as well.
  * The flow is the generator x0 of F, applied to that radius again and again, one full x0 every 10 seconds.
    x0 doubles the first quarter onto the first half, slides the second quarter along, and squeezes the far
    half onto the last quarter. Between whole steps the disc moves on the straight line from one map to the
    next. So the core swells, rings stream outward, and at the rim they are squeezed thinner and thinner until
    they run together into a glow: the edge takes half of what reaches it in every step, for ever. That edge is
    what the theorem is about: what a finite set loses at its boundary.
  * The mother is the core, magenta. In each step she divides: her whole body glows for 2.5 seconds, her
    nucleus parts in two, a membrane closes, both halves flash white-hot for about a second, and the outer
    half turns through violet and blue into a green ring. Half a step later the first green ring divides too.
  * Two out of one, at the scale of the venue, every 16.2 seconds (10 seconds times phi). A white cut flashes
    through the core, and the source splits into two. The two part to opposite sides of the middle of the
    venue, each carrying the whole pattern of rings at about six tenths of the scale, and hold for about three
    seconds with a seam of blue ground between them: one disc has become two copies of itself. Then one copy
    stretches back to the full scale as it glides part way home, while the other is pushed outward,
    squeezed and faded to nothing. The next generation starts from the survivor. The direction of the
    parting is new every time. While a copy moves, its rings blur into a glow, so no strand jumps.
  * The proof colours a piece by f(mean of its children), and outside a thin tube f sends a point of the ball
    to its antipode. Here the magenta mother stands exactly opposite the middle of her daughters' green arc on
    the hue circle, so no daughter keeps her mother's colour. Each later ring turns again, by a step the
    golden ratio shrinks. The steps never reach zero, so no two generations agree.

Colour, in OKLab and linear light. Daughters run from spring green near the core to lime-green at the rim; the
mother is magenta, their antipode. No gold, no teal. The ground, outside the disc and in the thin membranes
between rings, is a deep blue at a quarter drive: a far neighbour of both, never black and never green. Each
ring is a body: full drive at its middle, about two fifths at its edges, so it reads as a solid band of
strands. Slow clocks stretch the ages of the daughters, so over ten minutes and more the rings lean toward
spring green, then toward lime. Only a division flashes toward white, for about a second, never all the way.

Golden ratio: the hue steps and the width of the arc, the ratio of the venue division to the ring step, the
scale of the two copies (about 1/phi), and the clocks of the palette (89 and 610 seconds, each also times phi).

Nothing loops. Time is wall time. Each generation hashes its integer index to place the next survivor and
the direction the loser is pushed, so the venue never shows the same sequence twice. Scan data is not used.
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

NAME = "Thompson's Doubling"
DESCRIPTION = (
    "A disc of rings in whole strands spans the forest: a magenta core that keeps dividing, green rings that "
    "stream outward and are squeezed thin at the rim. Every 16 seconds the whole disc splits into two copies of "
    "itself; one stretches back to full size in a new place and the other is pushed outward and fades away."
)
DEFAULTS = {
    "speed": 1.0,
    "doubling": 1.0,
    "spectrum": 1.0,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_INV_PHI = 1.0 / _PHI
# The venue cache lives here, not in ctx.state: Studio clears ctx.state each time a controller drops or returns.
_LIVE: dict[str, Any] = {}

_STEP_S = 10.0  # one full x0 of the rings
_GEN_S = _STEP_S * _PHI  # one division of the whole disc, 16.2 s
_REACH = 0.45  # rim of the disc, as a share of the diagonal of the middle 80% of the venue in plan
_COPY = _INV_PHI  # each of the two copies carries the whole pattern at this share of the scale
_SPLIT_G, _APART_G, _HOLD_G, _GONE_G = 0.22, 0.42, 0.60, 0.95  # stages of a division, as shares of a generation
_PUSH = 0.5  # the losing copy is pushed this many rims further out as it is squeezed to nothing
_BLUR_S = 0.3  # a moving copy blurs its rings over the distance it moves in this time, so no strand jumps
_GRID_N = 2048  # radii at which a disc is drawn, a few thousandths of a venue unit apart
_REST = 0.3  # the survivor glides home to this share of the way it parted
_MOTHER = 326.0  # hue of the mother. With every drift she stays between 321 and 331: magenta.
_GOLDEN_DEG = 360.0 / _PHI**2  # the golden angle, 137.5 degrees
_ARC_DEG = _GOLDEN_DEG / _PHI**3  # the daughters' arc, 32.5 degrees: spring green when young, lime-green when old
_SPLIT_S = 2.5  # the mother's split: nucleus parts, membrane closes
_HOLD_S = 1.5  # then the two halves stand side by side
_TURN_S = 3.5  # then the outer half turns from magenta to green
_SPLIT_AT = 0.06, 0.55  # share of a step at which the mother splits, and at which her first ring does
_FLASH_S = 0.6, 0.9  # as a membrane closes both halves flash white-hot: rise and fall, slow enough for a 28 fps frame
_FLASH = 0.55  # how far toward white a flash takes them
_CUT_S = 0.7, 1.2  # the white cut through the core at a venue division: rise and fall
_CUT_W = 0.07  # half width of the cut, in venue units
_BLEND = 0.08  # the blend between two copies, in venue units
_SEAM = 0.04, 0.12  # the ground between two parted copies: solid within, gone beyond (venue units)
_SEEN = 0.05, 0.10  # rings narrower than these widths (venue units) run together into a glow
_GROUND_HUE, _GROUND = 264.0, 0.25  # deep blue at a quarter drive
_MEAN = 0.24  # the mean of all channels over the venue, as a share of full drive

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float, floor: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB, each close to the most saturated light the LEDs can make.

    Hues lighter than `lightness` are driven lower, so the green daughters do not outshine the magenta mother. Hues
    darker than `floor` get a little white, which lifts her nucleus to a hot magenta.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    white = np.linspace(0.0, 0.5, 51)[:, None, None]
    tints = rgb + white * (1.0 - rgb)
    light = (np.cbrt(tints @ _RGB_LMS.T) @ _LMS_LAB.T)[..., 0]
    rgb = tints[np.argmax(light >= floor, axis=0), np.arange(len(rgb))]  # the least white that reaches the floor
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1).astype(np.float32)


_WHEEL = _wheel(0.88, 0.68)
_GROUND_RGB = _wheel(1.0, 0.0)[int(2 * _GROUND_HUE)] * np.float32(_GROUND)


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _ease(a: float, b: float, x: float) -> float:
    """Smootherstep: speed and acceleration both start and end at zero, so a copy's blur fades in and out slowly."""
    u = min(max((x - a) / (b - a), 0.0), 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


# Hue lost against the mother, by generation (index 32 * generation). The mother stands exactly opposite the
# middle of her daughters' arc. So her first daughter is half a turn less half the arc away, and each later
# generation turns by the golden angle over a rising power of phi, from the fifth on. Those steps sum to the
# arc, so the rings run spring green to lime-green and close in on a green they never reach. Inside generation
# 0 the mother shades deeper magenta, and the half of her that leaves crosses violet and blue in a few strands.
_GEN_N = 1024  # fine enough that no hue steps more than a fraction of a degree
_steps = np.concatenate([[0.0, 180.0 - 0.5 * _ARC_DEG], _GOLDEN_DEG * _INV_PHI ** np.arange(5.0, 28.0)])
_turns = np.cumsum(_steps)
_TURNED = np.interp(
    np.arange(0, 23 * _GEN_N + 1) / _GEN_N, np.concatenate([[0.0, 0.45, 0.8], np.arange(1.0, 25.0)]), np.concatenate([[0.0, 28.0, 140.0], _turns[1:]])
).astype(np.float32)

# A ring, across its width w and through its division rho. Row 0 is a resting ring: a membrane at each edge and
# one bright middle. Along the rows the middle parts in two and a membrane grows across it. The last row is two
# resting rings side by side at half the width, which is where the next step starts.
_W_N, _RHO_N = 512, 64
_NUCLEUS = 0.34  # half width of the bright middle, as a share of its ring
_WALL = 0.2  # reach of a membrane into its ring: wide enough to cover a strand or two


def _cell_tables() -> tuple[np.ndarray, np.ndarray]:
    w = np.linspace(0.0, 1.0, _W_N)[None, :]
    rho = np.linspace(0.0, 1.0, _RHO_N)[:, None]
    part = rho * rho * (3.0 - 2.0 * rho)
    half = _NUCLEUS * (1.0 - 0.5 * part)

    def bump(centre: np.ndarray) -> np.ndarray:
        return 1.0 - _ss(0.2, 1.0, np.abs(w - centre) / half)  # a bright middle with wide soft shoulders

    nucleus = np.maximum(bump(0.5 - 0.25 * part), bump(0.5 + 0.25 * part))
    reach = _WALL * (1.0 - 0.5 * part)
    wall = np.maximum(1.0 - _ss(0.0, 1.0, np.minimum(w, 1.0 - w) / reach), part * (1.0 - _ss(0.0, 1.0, np.abs(w - 0.5) / (0.5 * _WALL))))
    return nucleus.astype(np.float32), wall.astype(np.float32)


_NUC, _MEM = _cell_tables()
_LEVEL_BODY, _LEVEL_MOTHER = 0.42, 0.55  # a ring's edges against its middle at full drive; the mother's body is fuller
_LEVEL_RIM = 0.45  # rings too thin to show run together into a glow at this level
_FLARE = 0.4  # while the mother divides, her whole body glows this much brighter
_HOT = 0.45  # and her nucleus moves this share of the way to white
_LEVEL_FAR = 0.92  # a daughter's middle against the mother's at 1
# Generation across the disc at the start of a step, by ring index: its value where the ring begins, and how
# much it climbs across the ring. The rings stand in generations 0, 1, 2, 2, then 3, 3, then 4, 4 and so on.
_GEN_AT = np.array([0.0, 1.0, 2.0, 2.0], dtype=np.float32)
_GEN_UP = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32)


def _h01(tag: str) -> float:
    return int.from_bytes(hashlib.blake2b(tag.encode(), digest_size=8).digest(), "big") / 2.0**64


def _mix(k: float, salt: int) -> float:
    """Hash of (generation number, salt) to [0, 1). The generation number is unbounded, so nothing cycles."""
    return _h01(f"thompson:{int(k)}:{salt}")


def _turn(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Phase in radians of a slow cycle, reduced in float64 so months of uptime lose no precision."""
    return _TWO_PI * math.fmod(tt / period_s + offset, 1.0)


def _venue(xyz: np.ndarray) -> dict[str, Any]:
    venue = _LIVE.get("venue")
    if venue is not None and venue["ref"] is xyz:
        return venue  # the engine passes one array per scene, so hashing every frame is waste
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
    if venue is None or venue["key"] != key:
        plan = pts[:, [0, 2]].astype(np.float64)
        lo, hi = np.percentile(plan, 10, axis=0), np.percentile(plan, 90, axis=0)
        n = len(pts)
        tree = cKDTree(pts)
        near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
        pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
        counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
        excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
        venue = _LIVE["venue"] = {
            "key": key,
            "plan": plan.astype(np.float32),
            "rim": max(1e-3, _REACH * float(np.hypot(*(hi - lo)))),
            "box": (0.5 * (lo + hi), np.maximum(0.5 * (hi - lo), 1e-6)),
            # The floor keeps the ground of the densest clusters above a tenth of full drive.
            "gain255": (np.clip(excess**-1.25, 0.42, 1.0) * np.float32(255.0))[:, None],
        }
        venue["light"] = float(venue["gain255"].sum())
    venue["ref"] = xyz
    return venue


def _reach(venue: dict[str, Any], g: float) -> np.ndarray:
    """How far from the middle of the venue the two copies of generation g part: a hashed direction, most of the
    way to the edge of the middle 80% of the venue in plan."""
    angle = _TWO_PI * _mix(g, 1)
    way = venue["box"][1] * (0.6 + 0.15 * _mix(g, 2)) * np.array([math.cos(angle), math.sin(angle)])
    return way * min(1.0, 0.6 * venue["rim"] / max(float(np.hypot(*way)), 1e-6))  # never further than 0.6 rims


def _sources(venue: dict[str, Any], tt: float, doubling: float) -> tuple[list[tuple[np.ndarray, float, float]], float, np.ndarray, np.ndarray]:
    """The two copies at time tt: (centre, rim, weight) each, the cut envelope, the cut's centre and direction.

    Before the split both copies are the same disc. They part to opposite sides of the middle of the venue and
    hold. Then one stretches back to the full scale as it glides part way home to the middle, while the other is
    pushed outward, squeezed and faded to nothing. The next generation starts from the survivor.
    """
    u = tt / _GEN_S
    g = math.floor(u)
    psi = u - g
    middle = venue["box"][0]
    here = middle + _REST * _reach(venue, g - 1.0)
    out = _reach(venue, g)
    win_at, lose_at, rest = middle + out, middle - out, middle + _REST * out
    away = out / max(float(np.hypot(*out)), 1e-6)
    rim = venue["rim"]
    part = doubling * _ease(_SPLIT_G, _APART_G, psi)
    back = _ease(_HOLD_G, _GONE_G, psi)
    # Without doubling the disc still moves from one rest to the next, as one.
    if doubling > 0.0:
        win = here + (win_at - here) * part + (rest - win_at) * back
    else:
        win = here + (rest - here) * _ease(_SPLIT_G, _GONE_G, psi)
    win_rim = rim * (1.0 - (1.0 - _COPY) * part * (1.0 - back))
    lose = here + (lose_at - here) * part - away * (rim * _PUSH * doubling * back)
    # The loser is squeezed to a small disc and fades as it goes, so its border never sweeps across the venue.
    lose_rim = rim * (1.0 - (1.0 - _COPY) * part) * (1.0 - 0.7 * back)
    since = (psi - _SPLIT_G) * _GEN_S
    cut = doubling * float(_ss(-_CUT_S[0], 0.0, since) * (1.0 - _ss(0.0, _CUT_S[1], since)))
    return [(win, win_rim, 1.0), (lose, lose_rim, doubling * (1.0 - _ease(_HOLD_G + 0.05, _GONE_G, psi)))], cut, here, away


def _rings(s: np.ndarray, tau: float, width: float, blur: float, rose: float, lean: float, spectrum: float, bass: float) -> tuple[np.ndarray, np.ndarray]:
    """Colour (linear RGB at drive) and presence over the ground of one disc, for radius share s (1 is the rim).

    blur is how far (venue units) the disc moves in _BLUR_S. Rings narrower than about twice that run together.
    """
    rate = 1.0 / _STEP_S
    p = np.minimum(s, np.float32(1.0))
    # Undo the part of the step done so far. The step is x0: slope 2 on the first quarter, 1 on the second,
    # 1/2 on the far half. Part way through, the slopes are 1 + tau, 1 and 1 - tau / 2.
    a, b = 0.25 * (1.0 + tau), 0.5 + 0.25 * tau
    first, last = p < a, p >= b
    p0 = np.where(first, p / (1.0 + tau), np.where(last, 1.0 - (1.0 - p) / (1.0 - 0.5 * tau), p - 0.25 * tau))
    # At the start of a step the first three quarters hold whole rings. Beyond, each quarter of what is left
    # holds the rings of the quarter before at half the width.
    far = np.maximum(1.0 - p0, np.float32(1e-6))
    halved = np.clip(np.floor(np.log2(0.5 / far)), 0.0, 20.0)
    squeezed = p0 >= 0.5
    m = np.where(squeezed, 0.75 - far * np.exp2(halved), p0) * np.float32(8.0)
    cell = np.minimum(np.floor(m), 3.0)
    w = np.clip(m - cell, 0.0, 1.0)
    cell = cell.astype(np.intp)

    # Division of the mother and of her first ring.
    divides = (cell < 2) & ~squeezed
    split = np.where(cell == 0, np.float32(_SPLIT_AT[0]), np.float32(_SPLIT_AT[1]))
    rho = _ss(0.0, 1.0, (tau - split) / np.float32(_SPLIT_S * rate)) * divides
    wi = (w * np.float32(_W_N - 1)).astype(np.intp)
    ri = (rho * np.float32(_RHO_N - 1)).astype(np.intp)
    nucleus, wall = _NUC[ri, wi], _MEM[ri, wi]
    # Generation is one continuous climb outward, a whole number at the heart of each ring. In a step every ring
    # grows one generation older. The mother does not: only the half of her that leaves does.
    climbs = np.where(cell == 0, w, np.where(cell == 1, np.maximum(w, 1.0 - w), 1.0))
    climbs = np.where(squeezed, 1.0, climbs)
    hers = np.where(squeezed, np.float32(0.0), np.clip(2.0 - m, 0.0, 1.0))
    start = hers * (_SPLIT_AT[0] + (_SPLIT_S + _HOLD_S) * rate)
    stop = 1.0 - hers * np.maximum(1.0 - start - _TURN_S * rate, 0.0)
    generation = _GEN_AT[cell] + _GEN_UP[cell] * w + squeezed * (halved + 1.0) + _ss(0.0, 1.0, (tau - start) / np.maximum(stop - start, 1e-3)) * climbs
    generation = np.maximum(generation - 0.5, 0.0)
    generation = np.where(generation < 1.0, _ss(0.1, 0.9, generation), generation)

    # Rings narrower than a strand or two run together into a glow toward the rim, so no strand flickers.
    # A ring's width in venue units, from where it stands now, so it does not jump when one step gives way to
    # the next: an eighth of the disc's area inside the middle, and a quarter of what is left beyond it.
    ring_w = width * np.where(p < 0.5, 0.125, 0.25 * (1.0 - p)) / (2.0 * np.sqrt(np.maximum(p, 0.01)))
    seen = _ss(_SEEN[0], _SEEN[1], ring_w) * (1.0 - _ss(0.1, 1.0, np.float32(blur) / np.maximum(ring_w, 1e-6)))
    nucleus = nucleus * seen + np.float32(_LEVEL_RIM) * (1.0 - seen)
    wall = wall * seen
    grown = np.minimum(generation, 1.0)
    daughter = _ss(0.5, 1.0, generation)
    depth = generation + 0.25 * (1.0 - nucleus) * (1.0 - daughter)
    depth = np.minimum(depth, 1.0) + np.maximum(depth - 1.0, 0.0) * lean
    turned = _TURNED[np.minimum(depth * _GEN_N, len(_TURNED) - 1).astype(np.intp)]
    hue = rose - turned * spectrum

    flare = np.where((cell == 0) & divides, np.sin(np.pi * rho), 0.0) * (1.0 - grown) * _FLARE
    age = np.maximum(_INV_PHI ** (0.5 * np.maximum(generation - 1.0, 0.0)), 0.5)
    body = (_LEVEL_BODY + 0.035 * bass) + (_LEVEL_MOTHER - _LEVEL_BODY) * (1.0 - grown)
    peak = 1.0 - (1.0 - _LEVEL_FAR * age) * grown
    level = (body + flare) * (1.0 - nucleus) + nucleus * peak
    since = (tau - split) / rate - _SPLIT_S
    flash = _ss(-_FLASH_S[0], 0.0, since) * (1.0 - _ss(0.0, _FLASH_S[1], since)) * divides * seen
    level = level + (1.0 - level) * flash
    rgb = _WHEEL.take((hue * 2.0).astype(np.intp) % 720, axis=0)
    hot = np.minimum(flare * nucleus * (_HOT / _FLARE) + flash * _FLASH, 0.6)
    rgb = (rgb + (np.float32(0.9) - rgb) * hot[:, None]) * level[:, None]
    # The membranes between rings show the ground, and past the rim the disc gives way to it.
    presence = (1.0 - 0.8 * wall) * (1.0 - _ss(0.94, 1.25, s))
    return rgb.astype(np.float32), presence.astype(np.float32)


def _paint(dist: np.ndarray, rim: float, blur: float, tau: float, rose: float, lean: float, spectrum: float, bass: float) -> np.ndarray:
    """One disc over the ground, at distance dist from its centre. The picture changes only along the radius, so it
    is drawn once along a line of radii and read off per strand. A moving disc is averaged over a span of radius
    as wide as its blur: no edge, of ring or of hue, crosses a strand faster than a frame can follow."""
    half = 0.5 * blur
    grid = np.linspace(0.0, float(dist.max()) + half + 1e-3, _GRID_N, dtype=np.float32)
    s = np.square(grid / np.float32(rim))  # share of the disc's area inside this radius: equal shares, equal rings
    rgb, presence = _rings(s, tau, rim, blur, rose, lean, spectrum, bass)
    line = _GROUND_RGB * (1.0 - presence)[:, None] + rgb * presence[:, None]
    step = float(grid[1] - grid[0])

    def read(table: np.ndarray, at: np.ndarray) -> np.ndarray:  # linear between the radii of the grid
        x = np.clip(at / np.float32(step), 0.0, _GRID_N - 1.001)
        i = x.astype(np.intp)
        f = (x - i)[:, None]
        return table[i] * (1.0 - f) + table[i + 1] * f

    if half < 1e-4:
        return read(line, dist).astype(np.float32)
    # The mean over [d - half, d + half] from the running integral. Inside the centre the span folds onto it.
    total = np.concatenate([np.zeros((1, 3), np.float32), np.cumsum(0.5 * (line[1:] + line[:-1]) * np.float32(step), axis=0)])
    inside = np.maximum(half - dist, 0.0)[:, None]
    out = read(total, dist + half) - read(total, np.maximum(dist - half, 0.0)) + line[0] * inside
    return (out / np.float32(blur)).astype(np.float32)


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Thompson's Doubling onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    doubling = float(np.clip(params.get("doubling", DEFAULTS["doubling"]), 0.0, 1.0))
    spectrum = float(np.clip(params.get("spectrum", DEFAULTS["spectrum"]), 0.0, 1.0))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))
    venue = _venue(xyz)
    plan = venue["plan"]

    tau = math.fmod(tt / _STEP_S, 1.0)  # both copies are the same pattern, so they share one step
    # Over ten minutes and more the daughters age faster in hue, then slower. The mothers stay magenta.
    lean = 1.0 + 0.15 * math.sin(_turn(tt, 610.0, 0.1)) + 0.09 * math.sin(_turn(tt, 610.0 * _PHI, 0.6))
    lean += 0.10 * math.sin(_turn(tt, 89.0 * _PHI))
    rose = _MOTHER + 3.0 * math.sin(_turn(tt, 144.0)) + 2.0 * math.sin(_turn(tt, 144.0 * _PHI, 0.3))

    copies, cut, here, away = _sources(venue, tt, doubling)
    # How fast each copy moves and changes scale, in venue units per wall second, measured inside one generation.
    start = math.floor(tt / _GEN_S) * _GEN_S
    t_b, t_a = max(tt - 0.05, start), min(tt + 0.05, start + _GEN_S - 1e-3)
    rate = max(0.0, float(params.get("speed", 1.0))) / (t_a - t_b)
    before, after = _sources(venue, t_b, doubling)[0], _sources(venue, t_a, doubling)[0]
    bass, _, _ = params.get("_audio", (0.0, 0.0, 0.0))
    kick, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    inner = 0.036 * kick + 0.07 * swell
    outer = 0.07 * wake + 0.07 * swell + 0.035 * treble
    scaled, paints = [], []
    for (centre, rim, weight), b, a in zip(copies, before, after):
        speed = (float(np.hypot(*(a[0] - b[0]))) + abs(a[1] - b[1])) * rate
        dist = np.hypot(plan[:, 0] - np.float32(centre[0]), plan[:, 1] - np.float32(centre[1]))
        if inner or outer:
            # The kick expands the core, then the fine rings follow. The rim stays pinned.
            weight_in = np.maximum(1.0 - np.square(dist / np.float32(rim)), 0.0)
            dist *= 1.0 - (np.float32(outer) + np.float32(inner - outer) * weight_in) * weight_in
        paints.append(_paint(dist, rim, speed * _BLUR_S, tau, rose, lean, spectrum, bass))
        scaled.append((np.square(dist / np.float32(rim)), rim, weight))
    # Each strand belongs to the copy whose rim it sits deeper inside, and the seam between them is soft.
    (s_a, rim_a, _), (s_b, rim_b, weight_b) = scaled
    gap = (np.sqrt(s_b) - np.sqrt(s_a)) * np.float32(0.5 * (rim_a + rim_b))
    near_a = _ss(-_BLEND, _BLEND, gap) if weight_b > 0.0 else np.ones(n, dtype=np.float32)
    # Outside its own disc the second copy gives way, so the border does not sweep as it shrinks.
    share_a = 1.0 - (1.0 - near_a) * np.float32(weight_b) * (1.0 - _ss(0.94, 1.25, s_b))
    out = paints[0] * share_a[:, None] + paints[1] * (1.0 - share_a)[:, None]
    # While the parted copies hold still, a seam of ground runs between them, so the forest reads as two discs.
    psi = math.fmod(tt / _GEN_S, 1.0)
    apart = doubling * float(_ss(_APART_G - 0.01, _APART_G + 0.05, psi) * (1.0 - _ss(_HOLD_G - 0.05, _HOLD_G + 0.01, psi)))
    if apart > 0.0:
        seam = np.float32(apart) * (1.0 - _ss(_SEAM[0], _SEAM[1], np.abs(gap)))
        out = out + (_GROUND_RGB - out) * seam[:, None]

    # The venue division: a white cut flashes across the core, square to the way the two copies part.
    if cut > 0.0:
        side = np.abs((plan[:, 0] - here[0]) * away[0] + (plan[:, 1] - here[1]) * away[1])
        reach = np.hypot(plan[:, 0] - here[0], plan[:, 1] - here[1]) / np.float32(venue["rim"])
        blade = np.float32(cut) * (1.0 - _ss(0.0, _CUT_W, side)) * (1.0 - _ss(0.35, 0.6, reach))
        out = out + (np.float32(0.9) - out) * blade[:, None].astype(np.float32)

    # The venue's mean light holds steady through flashes, divisions and the moves of the copies: one gentle
    # trim of the whole frame, so nothing swells or sags in unison.
    gain = venue["gain255"]
    light = float(np.dot(out.mean(axis=1), gain[:, 0]))
    out = out * np.float32(min(max(_MEAN * venue["light"] / max(light, 1e-6), 0.7), 1.4))

    # ── Dense-cluster damping and a clean dark floor ────────────────────────────────────────────
    out = np.minimum(out * gain, np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
