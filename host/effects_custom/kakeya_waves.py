"""Kakeya Wind: a wind of light that turns through every direction and can only blow along the wires that point its way.

Source: github.com/openai/math, family 079, "Local smoothing for the Euclidean wave equation"
(2026-10-25), read as raw research data that nobody outside OpenAI may have checked.

What the result unlocks. Before it, nobody knew, in four dimensions and up, whether needles that
point in different directions can be packed into less than the whole space (the Kakeya problem:
Davies settled the plane in 1971, Wang and Zahl three dimensions in 2025), or, in three dimensions
and up, whether a wave built from ever finer ripples can stay piled up beyond the instant of its
focus (Sogge's local smoothing conjecture). The manuscript claims both answers: every direction needs its
own room, and the pile-up costs at most a logarithm as the ripples get finer. If it holds, Fourier
sums with a slightly softened cutoff converge in every dimension (Bochner-Riesz). Those sums are
the mathematics under MRI, CT and radio imaging. The result certifies them. It changes no machine.

What each part of the picture is.

  * The needles are the venue's own wires. Every LED knows which way its wire runs, from the order
    of the LEDs along the strand.
  * The wind is the travel direction of one plane wave, the proof's basic piece. It turns about two
    axes at rates a golden ratio apart, so its track never closes and covers the sphere of
    directions the way a Fibonacci spiral does.
  * The proof's own tool is a filter that keeps only what lies along one direction, with a Gaussian
    weight in the angle (Section 2). Here the filter picks the wire that lies closest to the wind.
    That wire carries beads: the crests of the plane wave, seen only where a wire runs along its
    travel. Beads on neighbouring wires are out of step, as the proof gives every tube its own
    random sign, so they never line up across the venue.
  * As the wind turns, the beads leave one family of wires and take up another: the upright
    strands, then the leaning arms, the swag bottoms, the ground outlines, the stairs. No piece of
    wire answers two directions that are far apart. That is the Kakeya statement on this venue.
  * A gust is one wave packet. The proof's Kakeya section builds, for each small cap of directions,
    a wave that stays on one tube along that direction. Here a soft body of light enters the venue,
    travels along the wind down its own tube and leaves, and the next one takes another tube. Inside
    it the hue turns through violet and blue to cyan-white at the middle. A guest can read the
    wind from the way the gusts travel.
  * Wire the wind calls lights along its whole length at up to full drive, and its beads are the
    brightest thing in the venue. Wire it does not call rests at about a quarter drive in a far
    neighbour of the lit hue, 150 degrees round the cool side of the wheel. So the answering wire
    family is the form, and the rest is its ground.
  * The breath is the unlock. Wide filter: about a fifth of the wire answers, the beads are soft,
    and the hues of all directions draw together into close neighbours. That is the
    world before. Narrow filter: only wire that is truly parallel answers, the beads sharpen and
    carry a cyan-white head, and every answering wire shows the colour of its own direction. The light the wind
    hands out is the same in both states, because the theorem says sharpening costs almost nothing.

Colour. Hue is direction. A wire's hue is a quadratic form of its direction in a slowly tumbling
frame, so it does not depend on which way along the wire you read it, and it flows as the frame
tumbles. Most of the venue's wire runs close to one main direction, so a second term magnifies the
small lean of each wire away from that direction and reads it against a turning axis: two strands
side by side that lean apart by a few degrees take different hues, and trade them in half a
minute. The hues live on a sunset arc of OKLab hue: violet, magenta, rose, red, amber. An arc has
two ends and a middle, as the angle between two directions has, so wires that run far apart sit
far apart on it. The arc opens with the filter: neighbours when directions overlap, the whole arc
when they are kept apart. The lit wire's colour tours the arc with the wind's turn round the
compass, amber, red, rose, magenta and back, so no one family holds the picture for long, and its
ground turns with it through violet, blue and cyan. Each colour is driven by its brightest channel,
so amber at full drive is amber and not brown, and the ground is set by luminance at 18 to 30%
drive, so a cyan ground never outshines a magenta wire. The one bright colour
from outside the arc is cyan-white. It appears only where the wave
itself is: the head of a bead on wire that lies along the wind, and the middle of a gust.
Values are linear light (the controllers run with gamma correction off).

The golden ratio does three jobs: the two turning rates of the wind, the step in phase from one
wire to the next, and the ratios between every slow period, so nothing lines up twice. Time is the
wall clock, so no evening repeats another. Nothing here refers to where a viewer stands: parallel
wires look parallel from anywhere.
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

NAME = "Kakeya Wind"
DESCRIPTION = (
    "A wind of light turns slowly through every direction and can only blow along the wires that point its way, "
    "so beads of light stream down one family of wires, then leave it for another. From a 2026 manuscript that "
    "claims the Kakeya and local smoothing conjectures: every direction needs its own room. If it holds, it "
    "certifies the Fourier sums under MRI, CT and radio imaging, and changes no machine."
)
DEFAULTS = {
    "speed": 1.0,
    "beads": 0.7,
    "resolve": 0.0,
    "palette": 0.0,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0

# No period is a whole fraction of a day, so the same hour on two evenings never finds the picture in step.
_TILT_S = 55.0 * _PHI * _PHI  # the wind swings from upright to level and back
_SWEEP_S = 34.0 * _PHI  # and turns round the compass, a golden ratio faster
_BREATH_S = 29.0 * _PHI  # the filter narrows and widens
_BEAD_S = 1.4 * _PHI  # seconds for a bead to travel one bead spacing: about 14 LEDs a second
_BEAD_LEDS = 32.0  # bead spacing along a wire that lies exactly along the wind
_HUE_S = 61.0 * _PHI  # the frame that turns direction into hue tumbles
_GUST_S = 9.0 * _PHI  # seconds for a gust to cross the venue
_GUST_RUN = 3.4  # it starts and ends this many times the venue's reach from the middle of its tube
_GUST_HUE = 195.0  # cyan, the complement of the middle of the arc
_GUST_WIDE = 0.55  # radius of its tube, in bead spacings
_GUST_FRONT = 1.2  # its front rises over this length along the tube
_GUST_TAIL = 2.4  # and its tail fades over this length
_LEAN_S = 34.0 * _PHI  # and the axis that reads the small leans of near-parallel wires turns
_ARC = 72.0  # the sunset arc reaches this far to each side of its middle
_FORM_ARC = 64.0  # degrees of hue between wires that run far apart, each side of the centre, when the filter is narrow
_LEAN_ARC = 96.0  # degrees of hue between the two ends of the spread of leans
_HUE_MID = 30.0  # red, the middle of the lit wire's tour
_MEAN_LIGHT = 0.2  # the venue's mean light before gusts, as a share of full white
_GROUND_TURN = 150.0  # degrees of hue between the lit wire and its ground
_TOUR = 58.0  # the lit hue swings this far each side of the middle of the arc, from magenta-violet to amber
_SWELL_S = 5.0 * _PHI  # the slow swell on resting wire passes a point once in this many seconds
_SWELL_TURNS = 2.0  # swells per 83 LEDs of wire
_LUT = 512
_HOT = np.array([0.15, 1.0, 0.95], dtype=np.float32)  # cyan-white in linear light, the complement of the field

# The wire map of each venue lives here, not in ctx.state: Studio clears ctx.state each time a controller
# drops or returns, and a rebuild at that moment shows on the lights as a freeze.
_TOPO: dict[bytes, dict[str, Any]] = {}
_LAST: list[Any] = [None, None, None]  # xyz array, led index array, topology

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB, each the most saturated the LEDs can make.

    Hues lighter than `lightness` are driven lower, so yellow and cyan do not outshine blue and red.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1).astype(np.float32)


_VIVID = _wheel(0.8)
# The same colours with their brightest channel at full: level is then drive, so amber at full level is not brown.
_UNIT = (_VIVID / _VIVID.max(axis=1, keepdims=True)).astype(np.float32)
_UNIT_POWER = _UNIT.mean(axis=1)  # light given out by each hue at full level
# Resting wire glows at 18 to 30% drive: lower for light hues such as cyan, higher for deep blue and violet, so the
# ground never outshines the lit wire and never falls near black on a rig run at low master brightness.
_GROUND_DRIVE = np.clip(0.045 / (_UNIT @ np.array([0.2126, 0.7152, 0.0722])), 0.18, 0.30).astype(np.float32)


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _turn(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Phase in radians of a slow cycle, reduced in float64 so months of uptime lose no precision."""
    return _TWO_PI * math.fmod(tt / period_s + offset, 1.0)


def _drift(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Slow drift in [-1, 1] from two cycles a golden ratio apart, so its envelope never repeats."""
    return 0.5 * (math.sin(_turn(tt, period_s, offset)) + math.sin(_turn(tt, period_s * _PHI, 2.4 * offset)))


_U = np.linspace(0.0, 1.0, _LUT, endpoint=False)
# One bead spacing, 0 at the head. Behind the head a tail fades over 19 LEDs. Ahead of it the light rises
# over 8 LEDs, so no LED switches on in one frame.
_BEAD = np.maximum(np.clip(1.0 - (_U - 0.06) / 0.6, 0.0, 1.0) ** 1.3, _ss(0.75, 1.0, _U)).astype(np.float32)
_SOFT = (0.5 + 0.5 * np.cos(_TWO_PI * _U)).astype(np.float32)  # the same bead when the filter is wide: a swell
# The cyan-white head: a cosine bump about 19 LEDs wide. A steeper edge steps too far in one frame where the wind turns fast.
_CORE = np.square(np.cos(np.clip(np.minimum(_U, 1.0 - _U) / 0.3, 0.0, 1.0) * (math.pi / 2.0))).astype(np.float32)


def _build(pts: np.ndarray, groups: np.ndarray, index: np.ndarray) -> dict[str, Any]:
    """Which way the wire runs at every LED, and where each LED sits in the wave."""
    n = len(pts)
    pts64 = pts.astype(np.float64)
    tree = cKDTree(pts64)
    near_d, near_i = tree.query(pts64, k=min(n, 2))
    near_d, near_i = near_d.reshape(n, -1)[:, -1], near_i.reshape(n, -1)[:, -1]
    pitch = float(np.median(near_d[near_d > 1e-6])) if np.any(near_d > 1e-6) else 1.0

    # Runs of wire: LEDs in strand order, cut where the controller changes or the next LED is far away.
    order = np.lexsort((index, groups))
    p = pts64[order]
    cut = np.ones(n, dtype=bool)
    if n > 1:
        cut[1:] = (groups[order][1:] != groups[order][:-1]) | (np.diff(index[order]) > 6) | (np.linalg.norm(np.diff(p, axis=0), axis=1) > 8.0 * pitch)
    here = np.arange(n)
    first = np.maximum.accumulate(np.where(cut, here, 0))
    last = np.append(np.flatnonzero(cut)[1:], n)[np.cumsum(cut) - 1] - 1
    chord = p[np.minimum(here + 4, last)] - p[np.maximum(here - 4, first)]  # the wire's direction over 9 LEDs
    length = np.linalg.norm(chord, axis=1)
    lone = (last - first < 2) | (length < 1e-9)
    if lone.any():  # a stray LED takes the direction to its nearest neighbour, or upright if it has none
        chord[lone] = pts64[near_i[order][lone]] - p[lone]
        length = np.linalg.norm(chord, axis=1)
        chord[length < 1e-9] = (0.0, 1.0, 0.0)
        length = np.linalg.norm(chord, axis=1)
    chord /= length[:, None]
    # The map misplaces a few LEDs, and one bad chord would give its LED a direction, and so a hue, of its own.
    # Each LED takes the main axis of the chords of the 13 LEDs round it on its run. A chord and its reverse count alike.
    sums = np.concatenate([np.zeros((1, 3, 3)), np.cumsum(chord[:, :, None] * chord[:, None, :], axis=0)])
    axes = np.linalg.eigh(sums[np.minimum(here + 6, last) + 1] - sums[np.maximum(here - 6, first)])[1][:, :, -1]
    # The venue's main wire direction, and each wire's lean away from it. Most wire runs close to the main direction,
    # so the size of the lean is replaced by its rank among all the wire: small leans then spread as wide as large ones.
    # The lean fades to nothing on wire that runs square to the main direction, where its two readings would disagree.
    main = np.linalg.eigh(np.einsum("ni,nj->ij", axes, axes))[1][:, -1]
    main *= np.sign(main[np.argmax(np.abs(main))])
    side_a = np.cross(main, np.eye(3)[np.argmin(np.abs(main))])
    side_a /= np.linalg.norm(side_a)
    axes *= np.where(axes @ main < 0.0, -1.0, 1.0)[:, None]
    off = np.stack([axes @ side_a, axes @ np.cross(main, side_a)], axis=1)
    size = np.linalg.norm(off, axis=1)
    rank = np.argsort(np.argsort(size, kind="stable"), kind="stable") / max(n - 1, 1)
    off *= (np.sqrt(rank) * (1.0 - _ss(0.75, 0.97, size)) / (size + 0.02))[:, None]  # root: even over the disc
    # Magnifying a small lean magnifies the map's noise with it, so the lean is averaged over 17 LEDs of the run.
    lo, hi = np.maximum(here - 8, first), np.minimum(here + 8, last) + 1
    sums = np.concatenate([np.zeros((1, 2)), np.cumsum(off, axis=0)])
    lean = np.empty((n, 2))
    lean[order] = (sums[hi] - sums[lo]) / (hi - lo)[:, None]
    tangent = np.empty((n, 3))
    tangent[order] = axes

    # Each run starts a golden-ratio step out of phase with the last, and stretches the wave a little along
    # its own length, so beads on two wires side by side never sit at the same height.
    step = np.empty(n)
    step[order] = np.mod((np.cumsum(cut) - 1) / _PHI, 1.0) + 0.012 * (here - first)

    # Where each LED sits in the wave, in bead spacings, measured from the middle of its own run. Measured from one
    # point for the whole venue, the wave would race along far wires each time the wind turns.
    run = np.cumsum(cut) - 1
    middle = np.stack([np.bincount(run, weights=p[:, c]) for c in range(3)], axis=1) / np.bincount(run)[:, None]
    place = np.empty((n, 3))
    place[order] = (p - middle[run]) / (_BEAD_LEDS * pitch)

    site = (pts64 - np.median(pts64, axis=0)) / (_BEAD_LEDS * pitch)  # the same measure from the middle of the venue

    counts = np.asarray(tree.query_ball_point(pts64, 6.0 * pitch, return_length=True), dtype=np.float64)
    excess = np.maximum(1.0, counts / (2.0 * max(1.0, float(np.median(counts)))))
    return {
        "tangent": tangent.astype(np.float32),
        "place": place.astype(np.float32),
        "site": site.astype(np.float32),
        "reach": np.percentile(np.abs(site), 60, axis=0),  # how far the body of the venue spreads from its middle
        "step": step.astype(np.float32),
        "lean": lean.astype(np.float32),
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * 255.0).astype(np.float32)[:, None],
    }


def _topology(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    n = len(xyz)
    index = getattr(ctx, "led_indices", None)
    if _LAST[0] is xyz and _LAST[1] is index:  # the engine passes the same arrays every frame, so hashing them is waste
        return _LAST[2]
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    ids = getattr(ctx, "controller_ids", None)
    if index is None or len(index) != n or ids is None or len(ids) != n:
        groups, order_in = np.zeros(n, dtype=np.int64), np.arange(n, dtype=np.int64)  # no strand map: trust the order given
    else:
        groups, order_in = np.unique(np.asarray(ids, dtype=str), return_inverse=True)[1].astype(np.int64), np.asarray(index, dtype=np.int64)
    key = hashlib.blake2b(pts.tobytes() + groups.tobytes() + order_in.tobytes(), digest_size=8).digest()
    topo = _TOPO.get(key)
    if topo is None:
        if len(_TOPO) >= 4:
            _TOPO.pop(next(iter(_TOPO)))
        topo = _TOPO[key] = _build(pts, groups, order_in)
    _LAST[:] = [xyz, index, topo]
    return topo


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Kakeya Wind onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    beads = float(np.clip(params.get("beads", DEFAULTS["beads"]), 0.0, 1.5))
    resolve = float(np.clip(params.get("resolve", DEFAULTS["resolve"]), 0.0, 1.0))
    pinned = float(np.clip(params.get("palette", DEFAULTS["palette"]), 0.0, 1.0))
    tt = _EXTRAS.show_time(float(t))
    topo = _topology(xyz, ctx)
    tangent = topo["tangent"]

    # ── The wind: one direction, turning about two axes at rates a golden ratio apart ───────────
    beat, phrase, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, drift, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    tilt, sweep = _turn(tt, _TILT_S) + 0.04 * drift, _turn(tt, _SWEEP_S) + 0.055 * phrase
    wind = np.array([math.cos(tilt) * math.sin(sweep), -math.sin(tilt), math.cos(tilt) * math.cos(sweep)], dtype=np.float32)
    along = tangent @ wind
    across2 = np.float32(1.0) - along * along  # squared sine of the angle between wire and wind

    # ── The filter breathes. 0 is wide (the world before), 1 is narrow (every direction on its own wire). ──
    sharp = resolve if resolve > 0.004 else float(_ss(-0.9, 0.5, math.sin(_turn(tt, _BREATH_S))))
    share = int((0.22 - 0.12 * sharp) * (n - 1))  # this share of the wire lies inside the filter
    width = max(float(np.partition(across2, share)[share]), 0.004)
    bass, _, _ = params.get("_audio", (0.0, 0.0, 0.0))
    width *= 1.0 + 0.07 * bass
    answer = np.exp(across2 * np.float32(-0.69 / width))  # the proof's Gaussian weight: one half at the filter's edge

    # ── Beads: the crests of the plane wave, seen along the wires that answer ───────────────────
    phase = topo["step"] + np.float32(math.fmod(tt / _BEAD_S, 1.0) + 0.16 * beat + 0.06 * treble) - topo["place"] @ wind
    pi = ((phase - np.floor(phase)) * np.float32(_LUT)).astype(np.intp)
    bead = _BEAD.take(pi) * np.float32(sharp) + _SOFT.take(pi) * np.float32(1.0 - sharp)
    # Wire the wind does not call still carries the long slow swell that every wire answers, so no strand sits still.
    swell = topo["step"] * np.float32(_SWELL_TURNS) + np.float32(math.fmod(tt / _SWELL_S, 1.0) - 0.06 * beat - 0.16 * wake)
    swell = _SOFT.take(((swell - np.floor(swell)) * np.float32(_LUT)).astype(np.intp))
    # Resting wire is the ground: about a quarter drive. Wire the wind calls is lit along its whole length at up to full
    # drive, and its beads are the brightest thing. A narrow filter lights fewer wires, so each is driven harder and the
    # venue as a whole neither brightens nor dims: the estimate at work.
    # The Gaussian's long tail would light half the forest a little, so the lit wire takes a firm edge from it.
    called = _ss(0.2, 0.9, answer)
    lit = (np.float32(0.72) + bead * np.float32(beads * 0.85)) * np.float32(math.sqrt(1.0 / (1.0 - 0.55 * sharp)))

    # ── Gusts: wave packets. Each one travels down its own tube along the wind, and no two share a tube. ──
    site, gust = topo["site"], np.float32(0.0)
    run = 2.0 * _GUST_RUN * float(np.max(topo["reach"]))  # so a gust crosses a small venue as slowly as a large one
    for j in (0, 1):
        turn = tt / _GUST_S + 0.5 * j
        passes = math.floor(turn)
        along_tube = np.float32((turn - passes - 0.5) * run)
        # The tube of each pass goes through its own point of the venue, picked by golden-ratio steps.
        rel = site - (topo["reach"] * [2.0 * math.fmod((2.0 * passes + j) * g, 1.0) - 1.0 for g in (1.0 / _PHI, 1.0 / _PHI**2, 1.0 / _PHI**3)]).astype(np.float32)
        ahead = rel @ wind
        off2 = np.einsum("ij,ij->i", rel, rel) - ahead * ahead
        ahead -= along_tube
        # A short front and a long tail, so the way it travels can be read from any still moment.
        ahead *= np.where(ahead > 0.0, np.float32(1.0 / _GUST_FRONT), np.float32(1.0 / _GUST_TAIL))
        gust = gust + np.exp(off2 * np.float32(-1.0 / _GUST_WIDE**2) - ahead * ahead) * np.float32(math.sin(math.pi * (turn - passes)) ** 2)
    gust = gust * np.float32(min(beads * 1.4, 1.0))

    # ── Hue is direction, read in a tumbling frame. The fan opens as the filter narrows. ────────
    u, v = _turn(tt, _HUE_S), _turn(tt, _HUE_S * _PHI, 0.3)
    axis_a = np.array([math.cos(v), math.sin(u) * math.sin(v), math.cos(u) * math.sin(v)], dtype=np.float32)
    axis_b = np.array([-math.sin(v), math.sin(u) * math.cos(v), math.cos(u) * math.cos(v)], dtype=np.float32)
    form = np.square(tangent @ axis_a) - np.square(tangent @ axis_b)
    # Most of the venue's wire runs one way, so the form alone would paint it one colour. The lean of each wire
    # away from that main direction, magnified in the wire map, is read against a second turning axis.
    w = _turn(tt, _LEAN_S, 0.6)
    lean = topo["lean"] @ np.array([math.cos(w), math.sin(w)], dtype=np.float32)
    # The lit wire tours the whole sunset arc with the wind's turn round the compass: amber, red, rose, magenta, violet.
    centre = _HUE_MID - _TOUR + 2.0 * _TOUR * pinned if pinned > 0.004 else _HUE_MID + _TOUR * math.sin(sweep + 0.4 * _drift(tt, 72.0 * _PHI, 0.2))
    fan = 0.75 + 0.25 * sharp
    # The two terms are pressed into the arc with a tanh, so no wire leaves it however the terms add. The swell
    # shifts the hue a little along each wire, so a straight strand is not one flat colour.
    # 360 is added so the lookup index stays positive below the red end of the wheel.
    spread = np.float32(_FORM_ARC * fan / _ARC) * form + np.float32(_LEAN_ARC * fan / _ARC) * lean
    # Resting wire takes a far neighbour of the lit hue, 150 degrees round the cool side of the wheel, so the bright wire
    # and its ground never share a family. A wire on the filter's edge turns between the two through the sunset side.
    hue = np.float32(centre) + np.float32(0.35 * _ARC) * np.tanh(spread) + np.float32(26.0) * (swell - np.float32(0.5)) - np.float32(_GROUND_TURN) * (np.float32(1.0) - _ss(0.05, 0.45, answer))
    # Inside a gust the hue turns from the wire's own, down through violet and blue, to cyan at the middle. It turns
    # round the wheel and never fades across it, so the rim of a gust is deep blue and not a pale mix.
    hue -= np.minimum(gust, np.float32(1.0)) * (hue + np.float32(360.0 - _GUST_HUE))
    shade = ((hue + np.float32(360.0)) * np.float32(2.0)).astype(np.intp) % 720
    colour, power = _UNIT.take(shade, axis=0), _UNIT_POWER.take(shade)
    rest = _GROUND_DRIVE.take(shade) * (np.float32(0.85) + np.float32(0.3) * swell)
    level = rest + called * (np.minimum(lit, np.float32(1.0)) - rest)
    # The venue as a whole holds its brightness as the wind moves from a large wire family to a small one: a gentle
    # trim, never more than half down or a third up. It only bites hard on a venue whose wire all runs one way.
    level *= np.float32(min(max(_MEAN_LIGHT / max(float(level @ power) / n, 1e-3), 0.5), 1.3))
    calm = max(float(np.minimum(level, np.float32(1.0)) @ power) / n, 1e-6)
    # A gust adds its light on top: every wire inside it lifts a little, and wire along the wind lifts most.
    level += gust * (np.float32(0.25) + np.float32(0.5) * answer)
    rgb = colour * np.minimum(level, np.float32(1.0))[:, None]

    # The head of a bead is cyan-white on the wires that point most nearly along the wind. Inside a gust the heads widen,
    # and at its centre all the wire is cyan-white, so the gust reads as one body with a bright middle: where the wave itself is.
    core = _CORE.take(pi)
    head = np.minimum(answer * np.float32(0.85 * _ss(0.1, 0.7, sharp)) * core + gust * (np.float32(0.35) + np.float32(0.65) * answer) * np.maximum(core, gust), np.float32(1.0))[:, None]
    head = head * np.float32(min(beads * 1.4, 1.0))
    rgb = rgb * (np.float32(1.0) - head) + _HOT * head
    # A large gust may lift the venue's mean at most 15% above the calm field, so the venue never flares as one.
    rgb *= np.float32(min(1.0, 1.15 * calm / max(float(rgb.mean()), 1e-6)))

    # ── Dense-cluster damping and a clean dark floor ────────────────────────────────────────────
    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # The damping must not put out the resting glow of a dense cluster: no strand is ever fully off.
    out = np.maximum(out, colour * (rest * np.float32(255.0))[:, None])
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
