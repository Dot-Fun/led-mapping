"""Nine Fourths: a crystal of light that is bored through until it can lose no more.

Source: github.com/openai/math, family 379, "The matrix multiplication exponent is nine fourths" and
"Euclidean geometry in the asymptotic spectrum of tensors" (2026-11-24). These are machine-written
manuscripts that nobody outside OpenAI has checked. This file states what they claim.

The unlock. The school method multiplies two n-by-n matrices with n^3 products. Since Strassen (1969)
people have shared work between the entries to lower the exponent, from 3 to 2.81 and on down, and
nobody knew where the sharing stops. The floor could have been 2, the size of the answer. The paper
claims the exponent is exactly 9/4 over every field: an earlier paper reaches 9/4, and this one proves
that no arithmetic circuit goes lower. If it holds, a search of 57 years ends. The same exponent governs
every linear system, every matrix inversion and every determinant, so it is the floor of the arithmetic
under simulation, graphics and machine learning. The paper gives no practical algorithm, and this mode
shows none.

What each part of the light is:

  * The crystal. The work of a matrix product is a cube of index triples (i, j, k). The venue is that
    cube: a lattice with three equal axes. Its body diagonal stands upright, so no axis is vertical and
    no face is level. Warm light is work that must be done.
  * The tunnels. Matrix A sees the pair (i, j), B sees (j, k) and C sees (k, i). Each matrix bores
    square tunnels along the one axis it cannot see, and each has its own cool hue. A tunnel is work
    that sharing has removed. It is a lit violet hole at about a third of the matter's drive. It is brightest where it was cut last, and
    pulses of light run down it to the drill head, so each tunnel shows which way its drill travels. A
    drill head is a short pale line, and the matter just ahead of it glows.
  * The scales. Every block splits 2 by 2 by 2, and the boring repeats inside the smaller blocks. The
    mode draws three scales, because a fourth would be about eight LEDs wide on a strand forest and
    would read as speckle. Each of the smallest blocks is brightest in its core, so the crystal
    shows its lattice. At each scale each matrix keeps a share 2^(-1/4) of what it sees. That is the
    paper's extremal case: three wires of length 3/4 each, 9/4 together. So 2^(9/4) of every 8
    sub-blocks stay lit, and the lit body has dimension 9/4. It is more than a surface (exponent 2, the
    dream) and less than a solid (exponent 3, brute force). `lit_share` and the tests check that number.
  * The descent. Every few minutes the story is told again. Matter grows back to Strassen's 7 blocks
    of 8. Then drills travel along the three axes, at the largest scale first and the smaller scales
    after, and the exponent falls.
  * The floor. At 9/4 the drills stop. The matter that is left turns from orange to gold and holds
    still, and the drill heads stay as embers. The pulses still run in the tunnels, but they cut
    nothing. Waves still press through the crystal. A wave moves tunnels (it
    opens one for each one it closes), the embers flare, and when it has passed they stand where they
    stood. That is the lower bound: the amount cannot change. In the paper, too, the proof rests on
    rigidity: a motion that would save more is ruled out.

Limits of the picture. The lit body draws the count of products at each scale. A method that makes r
products of half size costs n^(log2 r), and r = 2^(9/4) on average here. The products of a real fast
algorithm are not points of the index cube.

Colour. Matter is one warm family, because it is one thing: each block is coral at its faces and amber
in its core, and on the floor the cores turn gold. Warm leads: matter runs near full drive and
tunnels at 20 to 42% drive, so they read as holes in the crystal, not as a second body, and no LED sits
near black. When a large tunnel swallows most of the site the venue grows darker and more violet, and the
matter that is left stands out. The three tunnel families are near neighbours in the violet arc of an OKLab
hue wheel (blue-violet, violet, purple), so a guest reads matter and space first and three
kinds of space second. Both show the smallest blocks, brightest in their cores. Warm and cool
never mix through grey: a tunnel wall is a deep rose and a drill head is a thin pale line. From one
descent to the next every anchor rotates inside its third by a step of the golden-ratio sequence.
Output is linear light, because the controllers run with gamma correction off.

The golden ratio does three jobs. Tunnel phases come from Fibonacci hashing (a multiplier of 2^32 / phi),
which spreads them evenly, so the share of open tunnels is the same everywhere. The two periods of the
tumble stand in golden ratio, so no orientation returns. The tempo classes of the drills and the palette
steps follow the same ratio, so nothing locks.

Nothing loops. Time is the wall clock, the lattice never comes back to an orientation, and each descent
draws its timing from a hash of its number. Nothing starts from dark and nothing dims for an event.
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

NAME = "Nine Fourths"
DESCRIPTION = (
    "A crystal of warm light fills the site while drills bore cool tunnels through it in three directions, "
    "inside ever smaller blocks. Then the boring stops, and what is left turns gold: no more can be removed. "
    "From a 2026 proof that matrix multiplication, the arithmetic under every linear system, simulation and "
    "learning model, has exponent exactly 9/4. It never repeats."
)
DEFAULTS = {
    "speed": 1.0,
    "glow": 0.6,
    "waves": 0.6,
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
# Studio clears ctx.state each time a controller drops or returns, so the venue cache lives here.
_LIVE: dict[str, Any] = {}

LEVELS = 3  # scales of boring. A fourth would be about eight LEDs wide on this venue and would read as speckle.
FLOOR_OPEN = 1.0 - 2.0 ** (-1.0 / 4.0)  # share of its tunnels each matrix has open at the floor: exponent 9/4
START_OPEN = 1.0 - (7.0 / 8.0) ** (1.0 / 3.0)  # and at the start of a descent: 7 blocks of 8, Strassen's 2.81
_COLS = LEVELS * 3  # one column for each (scale, matrix)
_AXIS = np.tile(np.arange(3), LEVELS)  # the axis a column's matrix cannot see, along which it bores
_SEEN1, _SEEN2 = (_AXIS + 1) % 3, (_AXIS + 2) % 3
_SCALE = np.repeat(2.0 ** np.arange(LEVELS), 3).astype(np.float32)
_SEED = (np.arange(_COLS, dtype=np.uint32) + np.uint32(1)) * np.uint32(0x632BE5AB)

_CELL = 1.5  # side of the largest block, in median venue radii
_SPIN_S = 1220.0  # one turn of the lattice about the vertical. Its edge passes about one LED in five seconds.
_TILT_DEG = 13.0  # the body diagonal leans this far off vertical, and the lean goes round every _SPIN_S / phi
_EPOCH_S = 233.0  # one telling of the descent
_TEMPO_S = (183.0, 113.0, 70.0)  # seconds a drill of each scale takes to come round again
_DRILL = (0.095, 0.076, 0.064)  # speed of a drill of each scale, in venue radii per second
_WAVE_S = 13.0 * _PHI  # one pressure wave may start in each slot of this length
_WAVE_PUSH = 0.2  # how far a wave moves a drill head, in blocks: about 11 LEDs here, and the head springs back
_HOLE = (0.2, 0.42)  # drive of a tunnel's light, dimmest to brightest: a lit hole about a third of the matter's drive
_CORE = 0.2  # how far a block of matter dims from its core to its faces
_DEEP = 0.9  # level of matter far from any drill head. Matter glows in front of a drill.
_BOW = 5.0  # reach of that glow ahead of a drill head, in soft lengths of the tunnel's end
_FLOW = 0.65  # depth of the pulses of light that run down a tunnel
_PULSE_S = 2.6  # seconds between two pulses at one place
_TAIL = 0.35  # and at its tail, as a share of that: a tunnel is brightest where it was cut last

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB at full saturation.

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
_PALE = np.array([1.0, 0.86, 0.62])  # the thin line of a tunnel wall and a drill head


def _at_hue(deg: float) -> np.ndarray:
    u = deg % 360.0 * 2.0
    i = int(u)
    return _VIVID[i % 720] * (1.0 - (u - i)) + _VIVID[(i + 1) % 720] * (u - i)


@functools.lru_cache(maxsize=4)
def _cool(hue: float) -> np.ndarray:
    """The three tunnel hues as (3, _COLS): one column of linear RGB for each (scale, matrix)."""
    three = np.stack([_at_hue(282.0 + hue), _at_hue(298.0 + hue), _at_hue(314.0 + hue)])
    three /= three.max(axis=1, keepdims=True)  # each at full drive, so _HOLE sets the drive
    return np.ascontiguousarray(np.tile(three, (LEVELS, 1)).T, dtype=np.float32)


def _ss(x: float) -> float:
    u = min(1.0, max(0.0, x))
    return u * u * (3.0 - 2.0 * u)


@functools.lru_cache(maxsize=4096)
def _h01(tag: str, k: int) -> float:
    """Hash of an epoch counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _turn(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Phase in radians of a slow cycle, reduced in float64 so months of uptime lose no precision."""
    return _TWO_PI * math.fmod(tt / period_s + offset, 1.0)


def _ramp_area(x: float) -> float:
    """Integral of the smooth step from 0 to x, continued as a straight line after x = 1."""
    u = min(1.0, max(0.0, x))
    return u * u * u - 0.5 * u**4 + max(0.0, x - 1.0)


@functools.lru_cache(maxsize=8)
def _drills(e: int) -> tuple[float, np.ndarray, np.ndarray]:
    """For telling e: where the boring stops, and each drill's phase at the start and its turns to the stop."""
    rest = 0.66 + 0.1 * _h01("rest", e)  # the boring stops here and the floor holds to the end of the telling
    base, total = np.empty((_COLS, 4)), np.empty((_COLS, 4))
    for col in range(_COLS):
        for cls in range(4):
            tag = f"p{col}.{cls}"
            turns = max(1.0, round(rest * _EPOCH_S / (_TEMPO_S[col // 3] * _PHI ** (cls / 4.0))))
            base[col, cls] = _h01(tag, e)
            total[col, cls] = turns + math.fmod(_h01(tag, e + 1) - _h01(tag, e) + 1.0, 1.0)  # so the next telling starts where this one ends
    return rest, base, total


def story(tt: float) -> dict[str, Any]:
    """Where the telling stands at wall-clock time tt.

    open    (LEVELS,) share of its tunnels each matrix has open at each scale
    phase   (_COLS, 4) phase of the drills in turns, for each (scale, matrix) and tempo class
    floor   0 while the boring runs, 1 while the crystal rests at exponent 9/4
    hue     palette rotation of this telling in degrees
    """
    e = math.floor(tt / _EPOCH_S)
    s = tt / _EPOCH_S - e
    rest, base, total = _drills(e)
    # Matter grows back at the smallest scale first. Then the drills open the largest scale first.
    span = rest - 0.1
    open_ = np.empty(LEVELS)
    for lv in range(LEVELS):
        back = _ss((s - 0.02 * (LEVELS - 1 - lv) / max(1, LEVELS - 1)) / 0.08)
        bore = _ss((s - 0.1 - span * 0.28 * lv) / (span * 0.44))
        open_[lv] = FLOOR_OPEN + (START_OPEN - FLOOR_OPEN) * back * (1.0 - bore)
    # The drills run from the start of the telling, slow down before `rest` and stand still on the floor.
    ramp = 0.05
    done = (ramp * _ramp_area(s / ramp) - ramp * _ramp_area((s - rest + ramp) / ramp)) / (rest - ramp)
    phase = np.fmod(base + total * done, 1.0)
    step = [10.0 * (math.fmod(k / _PHI, 1.0) - 0.5) for k in (e - 1, e)]
    return {
        "open": open_,
        "phase": phase,
        "floor": max(_ss((s - rest + 0.03) / 0.06), 1.0 - _ss(s / 0.06)),
        "hue": step[0] + (step[1] - step[0]) * _ss(s / 0.12),
    }


def _cells(rows: np.ndarray) -> dict[str, np.ndarray]:
    """Which tunnel each point lies in, for each (scale, matrix), and that tunnel's own numbers.

    rows is (3, N) and every result has N as its last axis: numpy works along long rows many times faster than
    along short ones.
    """
    idx = np.floor(rows * (np.float32(2.0) ** np.arange(LEVELS, dtype=np.float32))[:, None, None])  # (LEVELS, 3, N): the block on each axis
    a = idx[:, [1, 2, 0]].reshape(_COLS, -1)  # a tunnel is named by its block on the two axes its matrix sees
    b = idx[:, [2, 0, 1]].reshape(_COLS, -1)
    # Fibonacci hashing of the tunnel's two coordinates: the multiplier is 2^32 / phi.
    k = (a.astype(np.int32).view(np.uint32) * np.uint32(0x9E3779B1) + _SEED[:, None]) ^ (b.astype(np.int32).view(np.uint32) * np.uint32(0x85EBCA77))
    k ^= k >> np.uint32(15)
    k *= np.uint32(0x2C1B3C6D)
    k ^= k >> np.uint32(13)
    way = (k & np.uint32(1)).astype(np.float32) * np.float32(2.0) - np.float32(1.0)  # which way this tunnel's drill travels
    return {
        "idx": idx,
        "start": (k >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24),  # the tunnel's own phase offset
        "tempo": ((k >> np.uint32(1)) & np.uint32(3)).astype(np.intp) + (np.arange(_COLS) * 4)[:, None],  # its tempo class, as an index into the phase table
        "run": way * _WAVENUMBER[:, None],
    }


def openness(rows: np.ndarray, open_: np.ndarray, phase: np.ndarray, push: Any = 0.0, wall: float = 0.0, face: Any = 0.0, cells: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """How open each tunnel is at each point, where its drill head stands, the point's phase along the tunnel, and
    how far the point is inside the tunnel's walls and past its tail (1 well inside, 0 at a wall or at the tail).

    The second result is the distance from the point to the drill head in soft lengths: positive inside the
    tunnel, negative in the matter the drill has yet to reach. With `face` zero it is in turns.

    rows is (3, N) in lattice coordinates, one unit to the largest block. Each result is (_COLS, N), one row for
    each (scale, matrix). `wall` and `face` soften the tunnel walls and ends, in lattice units, and `face` may be
    one number for each row. With both zero
    the first result is 0 or 1. `cells` may come from a lattice turned a fraction of an LED away: a point that has
    crossed a wall since then lies inside the wall's soft edge, where the tunnel is shut either way.
    """
    cells = cells or _cells(rows)
    u = cells["start"] - phase.ravel().astype(np.float32)[cells["tempo"]]
    u += rows[_AXIS] * cells["run"]
    u += push
    u -= np.floor(u)
    # A tunnel is open from its tail at u = 0 to its drill head at u = open. Growth of `open` moves the head on.
    head = np.repeat(open_, 3).astype(np.float32)[:, None] - u
    if np.any(face):
        per_face = (1.0 / (face * _WAVENUMBER)).astype(np.float32)[:, None]
        head *= per_face
        inside: Any = np.minimum(u * per_face, np.float32(1.0))
        along = inside * np.clip(head, 0.0, 1.0)
    else:
        inside = np.float32(1.0)
        along = (head > 0.0).astype(np.float32)
    if wall > 0.0:
        side = np.empty_like(u)
        for lv in range(LEVELS):
            f = rows * np.float32(2.0**lv) - cells["idx"][lv]
            d = np.clip(np.minimum(f, np.float32(1.0) - f) * np.float32(2.0**-lv / wall), 0.0, 1.0)  # depth past the nearest wall on each axis
            side[3 * lv], side[3 * lv + 1], side[3 * lv + 2] = np.minimum(d[1], d[2]), np.minimum(d[2], d[0]), np.minimum(d[0], d[1])
        along *= side
        inside = inside * side
    return along, head, u, inside


# Phase a drill gains per lattice unit of travel, so that it moves at _DRILL: 1 / (tempo * speed).
_WAVENUMBER = np.repeat([_CELL / (t * v) for t, v in zip(_TEMPO_S[:LEVELS], _DRILL)], 3).astype(np.float32)
# Soft length of a tunnel's two ends, in LED pitches. The largest drills travel fastest, so their ends are the softest.
_FACE = np.repeat((5.0, 3.0, 3.0)[:LEVELS], 3)
_HEAD = np.repeat((1.0, 0.7, 0.45)[:LEVELS], 3).astype(np.float32)  # the smaller the drill, the fainter its pale line
# Pulses per turn of tunnel phase, so that two pulses stand 0.6 of a block apart at every scale.
_PULSES = (_SCALE / (np.float32(0.6) * _WAVENUMBER)).astype(np.float32)


def lit_share(blocks: int = 4, tt: float = 0.0) -> np.ndarray:
    """Share of the cells that stay lit at each scale on the floor, over `blocks`^3 of the largest blocks.

    The share at scale L is 2^(-3L/4) in expectation, so the count of lit cells grows by 2^(9/4) per scale.
    """
    n = blocks * 2**LEVELS
    g = (np.arange(n, dtype=np.float32) + np.float32(0.5)) / np.float32(2**LEVELS)
    rows = np.stack(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1)
    shut = 1.0 - openness(rows, np.full(LEVELS, FLOOR_OPEN), story(tt)["phase"])[0].reshape(LEVELS, 3, -1)
    return np.cumprod(shut.prod(axis=1), axis=0).mean(axis=1)


def _build(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    n = len(pts)
    centre = np.median(pts, axis=0)
    rel = pts.astype(np.float64) - centre
    radius = float(np.median(np.linalg.norm(rel, axis=1)))
    radius = radius if radius > 1e-6 else 1.0
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else radius
    # Dense-cluster damping: count neighbours in a wide ball and damp only well above the median.
    counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    return {
        "key": key,
        "ref": None,
        "cells": None,
        "rel": np.ascontiguousarray((rel / (_CELL * radius)).T, dtype=np.float32),  # (3, N) in lattice units, before the tumble
        "pitch": pitch / (_CELL * radius),  # one LED pitch in lattice units
        "reach": float(np.percentile(np.linalg.norm(rel, axis=1), 99)) / (_CELL * radius),
        "gain255": np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0),
    }


# A rotation that takes the vertical to the body diagonal of the lattice, so the three axes stand alike.
_D = np.ones(3) / math.sqrt(3.0)
_E1 = np.cross([0.0, 1.0, 0.0], _D) / np.linalg.norm(np.cross([0.0, 1.0, 0.0], _D))
_UPRIGHT = np.stack([_E1, _D, np.cross(_E1, _D)], axis=1) @ np.stack([_E1, [0.0, 1.0, 0.0], np.cross(_E1, [0.0, 1.0, 0.0])], axis=0)


def _tumble(tt: float) -> np.ndarray:
    """Venue-to-lattice rotation: a slow spin about the vertical and a lean whose direction goes round."""
    spin, lean, tilt = _turn(tt, _SPIN_S), _turn(tt, _SPIN_S / _PHI, 0.3), math.radians(_TILT_DEG)
    cs, sn, cl, sl, ct, st = math.cos(spin), math.sin(spin), math.cos(lean), math.sin(lean), math.cos(tilt), math.sin(tilt)
    about_y = np.array([[cs, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, cs]])
    to_lean = np.array([[cl, 0.0, sl], [0.0, 1.0, 0.0], [-sl, 0.0, cl]])
    lean_over = to_lean @ np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]]) @ to_lean.T
    return _UPRIGHT @ lean_over @ about_y


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Nine Fourths onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    glow = float(np.clip(params.get("glow", DEFAULTS["glow"]), 0.0, 1.5))
    waves = float(np.clip(params.get("waves", DEFAULTS["waves"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t))

    topo = _LIVE.get("topo")
    if topo is None or topo["ref"] is not xyz:  # the engine passes one array per scene, so hashing every frame is waste
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
        if topo is None or topo["key"] != key:
            topo = _LIVE["topo"] = _build(pts, key)
        topo["ref"] = xyz

    now = story(tt)
    floor = now["floor"]
    # Every per-LED array below has the LEDs along its last axis, which numpy handles several times faster.
    rows = _tumble(tt).astype(np.float32) @ topo["rel"]
    pitch = topo["pitch"]

    # ── Pressure waves on the floor: a shell of phase shift that passes and leaves every tunnel where it stood ──
    push: Any = 0.0
    press = None
    if waves > 0.0 and floor > 0.0:
        ew = math.floor(tt / _WAVE_S)
        age = tt / _WAVE_S - ew
        away = rows - rows[:, int(_h01("wave", ew) * n)][:, None]
        ring = (np.sqrt((away * away).sum(axis=0)) - np.float32(2.2 * topo["reach"] * age)) * np.float32(1.0 / 0.8)
        press = np.exp(-ring * ring) * np.float32(floor * _ss(age / 0.08) * (1.0 - _ss((age - 0.8) / 0.2)))
        push = (np.float32(_WAVE_PUSH * min(1.0, waves)) * _WAVENUMBER)[:, None] * press

    # Move drill heads along their own tunnels, leaving the lattice and open fraction intact.
    kick, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    if kick or wake or swell:
        # The widest bores lead, the fine cutters catch up on the trailing edge.
        drive = np.float32(wake) + _HEAD * np.float32(kick - wake)
        push = push - (_WAVENUMBER * (np.float32(0.045) * drive + np.float32(0.025 * wake + 0.07 * swell)))[:, None]

    # ── The boring: how open each tunnel is here, and which matrix opened it ─────────────────────
    # The lattice turns a small fraction of an LED in a quarter of a second, so the tunnel lookup is redone that often.
    stamp = math.floor(tt * 4.0)
    cells = topo["cells"]
    if cells is None or cells["stamp"] != stamp:
        cells = topo["cells"] = dict(_cells(_tumble(stamp / 4.0).astype(np.float32) @ topo["rel"]), stamp=stamp)
    hole, head, u, inside = openness(rows, now["open"], now["phase"], push, wall=0.7 * pitch, face=_FACE * pitch, cells=cells)
    matter = (np.float32(1.0) - hole).prod(axis=0)  # 1 where no tunnel is open
    # A drill head is the working face of a tunnel: a pale line just inside it, and a glow in the matter ahead of it.
    edge = (np.maximum(np.float32(1.0) - np.abs(head - np.float32(0.6)), np.float32(0.0)) * hole * _HEAD[:, None]).max(axis=0)
    bow = (np.clip(head * np.float32(1.0 / _BOW) + np.float32(1.0), 0.0, 1.0) * inside).max(axis=0)
    # A tunnel shines most where it was cut last, and pulses of light run down it to the drill head.
    fresh = np.minimum(u * (1.0 / np.repeat(now["open"], 3)).astype(np.float32)[:, None], np.float32(1.0))
    beat = u * _PULSES[:, None] - np.float32(math.fmod(tt / _PULSE_S, 1.0) + 0.18 * treble)
    beat -= np.floor(beat)
    beat = np.abs(beat + beat - np.float32(1.0))
    # Each of the smallest blocks is brightest in its core, so the crystal shows the lattice the drills follow.
    f = rows * np.float32(2.0 ** (LEVELS - 1))
    f -= np.floor(f)
    core = np.minimum(np.minimum(f, np.float32(1.0) - f).min(axis=0) * np.float32(4.0), np.float32(1.0))
    _, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    tail = _TAIL + 0.045 * mid
    shine = (np.float32(tail) + np.float32(1.0 - tail) * fresh * fresh) * (np.float32(1.0 - _FLOW) + np.float32(_FLOW) * beat * beat)
    shine *= np.float32(1.0 - _CORE) + np.float32(_CORE) * core  # the lattice shows in the tunnels too
    shine = hole * (np.float32(_HOLE[0]) + np.float32(_HOLE[1] - _HOLE[0]) * shine)

    # ── Colour: one warm family for matter, three cool neighbours for the three matrices ─────────
    # A block of matter is coral at its faces and amber in its core, and the core turns gold on the floor.
    face_hue, core_hue = 34.0 + now["hue"] + 10.0 * floor, 60.0 + now["hue"] + 18.0 * floor
    face_rgb, core_rgb = (_at_hue(h) * (0.94 + 0.06 * floor) for h in (face_hue, core_hue))
    rgb = _cool(now["hue"]) @ shine  # (3, N)
    rgb *= (np.float32(1.0) - matter) / np.maximum(hole.sum(axis=0), np.float32(1e-6))
    lit = matter * (np.float32(1.0 - _CORE) + np.float32(_CORE) * core) * (np.float32(_DEEP) + np.float32(1.0 - _DEEP) * bow * bow)
    if press is not None:
        lit *= np.float32(1.0) + np.float32(0.7) * press  # matter glows where a wave presses on it
    rgb += (face_rgb.astype(np.float32)[:, None] + (core_rgb - face_rgb).astype(np.float32)[:, None] * core) * lit
    # Where matter meets a tunnel the two lights would add up to pale pink. Take the grey out, so the wall is a deep rose.
    rgb -= np.float32(3.6) * matter * (np.float32(1.0) - matter) * rgb.min(axis=0)
    # On the floor the drill heads stand still as embers, and flare when a wave presses on them.
    ember = (1.0 - floor) + floor * (0.2 if press is None else np.float32(0.2) + np.float32(0.8) * press)
    rgb += (_PALE.astype(np.float32)[:, None] - rgb) * (np.float32(min(1.0, 1.3 * glow)) * ember * edge)

    # ── Dense-cluster damping and a clean dark floor ────────────────────────────────────────────
    out = rgb * topo["gain255"]
    out *= np.minimum(np.float32(1.0), np.float32(255.0) / np.maximum(out.max(axis=0), np.float32(1e-6)))  # clip keeps the hue
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return np.ascontiguousarray(out.T, dtype=np.float32)
    return np.ascontiguousarray(np.rint(out).astype(np.uint8).T)
