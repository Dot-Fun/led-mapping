"""One Free Factor: an endless journey into the tree of the free group, where every fork is the same fork.

Source: github.com/openai/math, family 287, "An isomorphism of the free group factors" (OpenAI,
2026-09-23, machine-written and not yet checked outside OpenAI). It claims that the von Neumann
algebras of the free groups on 2 and on 3 generators are the same object. With classical results
(Voiculescu, Radulescu, Dykema) it would follow that all free group factors are one factor, that every
corner of that factor, at any size, is the whole of it again, and that the number of generators belongs
to the description and not to the thing. The unlock stays inside mathematics.

What the light does, and what each part is:

  * The form is the Cayley tree of the free group on two generators a and b, as one rigid solid body.
    A fork is a group element. Four limbs leave it in tetrahedral directions, one for each of a, b and
    their inverses. A reduced word never turns back, so each limb ends in a fork of three more.
  * Every limb is 1/phi the length of its parent and turned 360/phi^6 degrees round it, so the endless
    word winds in as a tight whorl and the tree is the same at every scale.
  * The body never rests. It swells by phi and turns once per step about a tilted axis, so the next
    fork along an endless reduced word arrives exactly where and as large as the last one was. The
    zoom never ends and never arrives anywhere new. Twigs bud at the heart, limbs grow, thicken and
    swing outward.
  * Every corner is the whole. The venue is cut into corners, each no wider than 45 LED pitches,
    and each corner holds the whole tree again at its own size, about its own heart. That is the
    statement that a corner of the factor, at any size, is the factor again (fundamental group all
    positive reals).
  * The unlock is the regrouping, every 26 s (10 s times phi squared), over 8 s. The flow slows to half, the
    shape holds, and the same limbs are repainted from the heart of each corner outward. Read as the free
    group on 2 generators, the tree has 2 colours. The subgroup of words with even exponent sum has
    index 2 and, by Schreier, 3 free generators: its tree is this same tree with one kind of limb drawn
    into the forks, and it has 3 colours. Exponent sum modulo 4 gives 5 generators and 5 colours.
    Before the theorem these were three algebras as far as anyone could prove. The light shows one
    tree under all three paintings.
  * A limb drawn into a fork keeps its shape and gives up its colour: it takes the colour of the night
    with a white thread along it, the colour of the fork knots (the identity), so pairs or fours of
    forks join into one larger fork.

The endless word is hashed in blocks, so the colours along the journey never repeat. The shape is the
same fork for ever: that is the theorem, not a loop.

Colour. One generator is one hue, and a letter and its inverse are one generator. A Haar unitary (the
image of a generator in the factor) is spread evenly round the circle, so the generators sit as far
apart as the wheel allows: a complementary pair for 2, a triad for 3, and a pentad for 5, taken in
pentagram order (steps of 144 degrees, next to the golden angle). Hues come from an OKLab wheel of
equal lightness, light hues driven lower. The whole wheel turns one golden angle (137.5 degrees) at
each regrouping, so over the evening the tree is painted round the whole wheel and no painting lines
up with an earlier one. The one exception is a band round LED green: that is navier_turing's ink and
harsh on these LEDs, so the wheel takes the least extra turn that keeps every generator out of it.
Limb cores run at full drive, a little hotter along the axis, and fall to a tenth at the rim, so a
limb is a tube with a bright centre and a dark outside. Where two limbs are equally near, an LED
takes half of each. Far from every limb the light is the night: a tenth of full drive in the hue halfway between two
neighbouring generators (one out of the green, chosen by hash), so the ground is a different hue
from every limb, and nothing is ever off. In a regrouping each hue turns the short way round the
wheel to its new colour. The fork knots are white, the identity, which belongs to no generator.

Output is linear light (the controllers run with gamma correction off).
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
import threading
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

NAME = "One Free Factor"
DESCRIPTION = (
    "You travel for ever into a branching tree of light. Every fork you reach is the same fork, and every "
    "26 seconds the same branches are repainted in two colours, then three, then five, while the tree never "
    "changes: all free group factors are one. It never repeats."
)
DEFAULTS = {
    "speed": 1.0,
    "knots": 0.6,
    "halo": 0.5,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
# The venue's tables live here, not in ctx.state: Studio clears ctx.state each time a controller drops or returns.
_LIVE: dict[str, Any] = {}

_STEP_S = 10.0 / _PHI  # seconds to travel from one fork to the next (6.2), fast enough that limbs plainly swing past
_SLOT_S = 10.0 * _PHI**2  # one regrouping per slot, 26.2 s: the main event shows inside any 30 s
_HOLD_S = 8.0  # length of a regrouping
_LOST_S = _HOLD_S / 4.0  # flow time a regrouping takes away: the flow slows to half at its middle and never rests
_REACH = 45.0  # widest corner of the venue that holds one tree, in LED pitches from its heart
_LEAST = 40  # fewest LEDs in a corner
_SIZE = 0.9  # limb length of the second smallest level at the start of a step, over the reach of its corner
_UP = 5  # levels above that one. The largest limbs are far longer than their corner.
_DEPTH = _UP + 3  # levels in all. Smaller limbs would fall below the gap between strands.
_TUBE = 0.4  # limb radius over limb length
_KNOT = 0.42  # fork knot radius over limb length
_QMAX = 5.0  # this many radii from every limb the light is the night colour
_PHASES = 32  # table rows per step
_RAMP = 48  # colour table entries from a limb's axis out to the night
_MIXES = 17  # colour tables from one painting to the next
_BAND = 1.0  # width of the band where a regrouping is under way, over the reach of a corner
_FLOOR = 0.30  # level of the night colour: a ground in another hue, well under the limbs, never near black
_AROUND = 0.25  # level of a limb's colour at its rim, where the night begins
_GOLDEN = 360.0 / _PHI**2  # the golden angle, 137.5 degrees: the wheel's turn at each regrouping
_GREEN, _GREEN_HALF = 150.0, 35.0  # OKLab hue of LED green, and how near a generator may come to it (chartreuse to sea green)
_FEATHER = 0.2  # two limbs share an LED when it is this many radii nearer one than the other, or less
_WHITE = np.array([1.0, 0.94, 0.88], dtype=np.float32)  # white (LEDs run a little blue): forks, and limbs drawn into forks

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB, none lighter than `lightness` or above 1.45 channels of power."""
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    rgb = rgb * np.minimum(1.0, 1.45 / rgb.sum(axis=1))[:, None]
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.86)


def _at_hue(deg: Any) -> np.ndarray:
    """Colour of a hue angle (scalar or array), interpolated between table entries."""
    u = np.asarray(deg, dtype=np.float64) % 360.0 * 2.0
    i = np.floor(u).astype(np.intp)
    f = (u - i)[..., None]
    return _VIVID[i % 720] * (1.0 - f) + _VIVID[(i + 1) % 720] * f


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _h01(tag: str, k: int) -> float:
    """Hash of a counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix about a unit axis."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


# ── The fork ────────────────────────────────────────────────────────────────────────────────────
# In a fork's own frame the limb to its parent runs down the z axis, and three limbs of length 1 leave at
# the tetrahedral angle, 120 degrees apart round z. A child fork sits at the end of its limb, 1/phi the size,
# with its own z along that limb and a twist of 360/phi^6 degrees. A small twist winds the journey into a
# tight whorl, so limbs near the eye are as large as they can be.
_BETA = math.acos(1.0 / 3.0)
_F0 = np.array([math.sin(_BETA), 0.0, math.cos(_BETA)])
_F3 = np.stack([_rot(np.array([0.0, 0.0, 1.0]), _TWO_PI * i / 3.0) @ _F0 for i in range(3)]).astype(np.float32)
_COS3 = np.cos(_TWO_PI * np.arange(3) / 3.0).astype(np.float32)
_SIN3 = np.sin(_TWO_PI * np.arange(3) / 3.0).astype(np.float32)
_CHILD = _rot(np.array([0.0, 1.0, 0.0]), _BETA) @ _rot(np.array([0.0, 0.0, 1.0]), _TWO_PI / _PHI**6)
# The journey always takes the first limb. Parent to child is then one fixed spiral similarity: a turn of
# _THETA about _AXIS through _EYE, and a scale of 1/phi. The eye is the end of the endless word.
_EYE = np.linalg.solve(np.eye(3) - _CHILD / _PHI, _F0)
_THETA = math.acos((np.trace(_CHILD) - 1.0) / 2.0)
_AXIS = np.array([_CHILD[2, 1] - _CHILD[1, 2], _CHILD[0, 2] - _CHILD[2, 0], _CHILD[1, 0] - _CHILD[0, 1]]) / (2.0 * math.sin(_THETA))
_DOWN = (_PHI * _CHILD).astype(np.float32)  # row vectors: child coordinates = (p - _F0) @ _DOWN


def _phase(v: np.ndarray, f: float) -> tuple[np.ndarray, ...]:
    """For every LED, f of the way through a step: radii to the nearest limb and to the next nearest, which limbs those are, and radii to the nearest fork.

    A limb is coded as the level where the LED's path left the journey, the limb it left by, and how
    letters and exponent sums add up along the side path for each of the four letters that limb may be.
    """
    n = len(v)
    a = _UP + f
    p = (_EYE + (v @ _rot(_AXIS, a * _THETA).T) * _PHI**-a).astype(np.float32)
    f0 = _F0.astype(np.float32)
    grown = float(_ss(0.0, 1.0, f))  # over a step the smallest level grows in and the largest, by then far outside, fades out
    q1 = np.full(n, _QMAX, np.float32)
    q2 = np.full(n, _QMAX, np.float32)
    c1 = np.zeros(n, np.uint16)
    c2 = np.zeros(n, np.uint16)
    knot = np.full(n, 9.0, np.float32)
    on_path = np.ones(n, bool)
    left = np.zeros(n, np.uint16)
    delta = np.zeros(n, np.int16)
    sums = np.zeros((4, n), np.int16)
    for level in range(_DEPTH):
        late = _QMAX * (1.0 - grown) if level == _DEPTH - 1 else _QMAX * grown if level == 0 else 0.0
        dots = p @ _F3.T
        pp = np.einsum("ij,ij->i", p, p)
        knot = np.minimum(knot, np.sqrt(pp) / _KNOT + late)
        packed = (sums[0] & 3) | ((sums[1] & 3) << 2) | ((sums[2] & 3) << 4) | ((sums[3] & 3) << 6)
        for r in range(3):  # the three limbs that leave this fork
            along = np.clip(dots[:, r], 0.0, 1.0)
            gap = np.sqrt(np.maximum(pp - along * (2.0 * dots[:, r] - along), 0.0))
            q = gap / (np.float32(_TUBE) * (1.0 - along * np.float32(0.2))) + late  # a limb tapers a little along its length
            # Past a fork the three limbs carry the letters before, same as and after the incoming one.
            code = np.where(on_path, np.uint16((level * 4 + r) << 10), (left << 10) | (((delta + (r - 1)) & 3) << 8) | packed).astype(np.uint16)
            nearer = q < q1
            second = ~nearer & (q < q2)
            c2 = np.where(nearer, c1, np.where(second, code, c2))
            q2 = np.where(nearer, q1, np.where(second, q, q2))
            c1 = np.where(nearer, code, c1)
            q1 = np.where(nearer, q, q1)

        s = np.argmax(dots, axis=1)  # the LED's own limb, and the fork at its end
        new = on_path & (s != 0)
        left[new] = level * 4 + s[new]
        old = ~on_path
        delta[old] += s[old] - 1
        on_path = on_path & (s == 0)
        side = ~on_path
        for h in range(4):  # letters 0, 1 are a, b and 2, 3 are their inverses
            sums[h, side] += np.where(((h + delta[side]) & 3) < 2, 1, -1)
        c, sn = _COS3[s], _SIN3[s]
        p = np.stack([c * p[:, 0] + sn * p[:, 1], c * p[:, 1] - sn * p[:, 0], p[:, 2]], axis=1)  # turn the LED's limb onto the first limb
        p = (p - f0) @ _DOWN
    return q1, q2, c1, c2, knot


# ── The endless word ────────────────────────────────────────────────────────────────────────────
_BLOCK = 32
_BLOCKS: dict[int, tuple[list[int], list[int]]] = {}


def _word(k: int) -> tuple[int, int]:
    """Letter that leads to fork k of the journey (0, 1 for a, b and 2, 3 for their inverses), and the fork's exponent sum modulo 4.

    The word is hashed in blocks of 32 letters. Each block is reduced, joins its neighbours without
    cancelling, and has exponent sum 0 modulo 4, so any letter is found without counting from the start.
    """
    b, i = divmod(k, _BLOCK)
    hit = _BLOCKS.get(b)
    if hit is None:
        if len(_BLOCKS) > 8:
            _BLOCKS.clear()
        sign = [1] + [1 if _h01("sign", b * _BLOCK + j) < 0.5 else -1 for j in range(1, _BLOCK - 4)]
        sign += [-1, 1, -1, 1] if sum(sign) % 4 == 0 else [1, 1, -1, 1]
        letters, sums, kind, total = [], [], 0, 0
        for j in range(_BLOCK):
            pick = int(_h01("kind", b * _BLOCK + j) < 0.5)
            kind = pick if j == 0 or sign[j] == sign[j - 1] else 1 - kind  # a letter never follows its own inverse
            total += sign[j]
            letters.append(kind + (0 if sign[j] > 0 else 2))
            sums.append(total % 4)
        hit = _BLOCKS[b] = (letters, sums)
    return hit[0][i], hit[1][i]


_CODES = np.arange(65536)
_C_LEVEL, _C_LIMB, _C_DELTA = _CODES >> 12, (_CODES >> 10) & 3, (_CODES >> 8) & 3
_C_SUMS = np.stack([(_CODES >> (2 * h)) & 3 for h in range(4)])


def _labels(k: int) -> np.ndarray:
    """For every limb code, where the limb's colours start in the palette when the journey is at fork k: _RAMP * (letter * 4 + exponent sum where the limb starts)."""
    cache = _LIVE.setdefault("labels", {})
    hit = cache.get(k)
    if hit is None:
        if len(cache) > 3:
            cache.clear()
        nxt = np.zeros(16, np.intp)
        start = np.zeros(16, np.intp)
        sides = np.zeros((4, 16), np.intp)
        for level in range(_DEPTH):
            j = k - _UP + level
            came, here = _word(j)
            nxt[level], start[level] = _word(j + 1)[0], here
            rest = [x % 4 for x in (nxt[level] + 1, nxt[level] + 2, nxt[level] + 3) if x % 4 != (came + 2) % 4]
            sides[1, level], sides[2, level] = rest[0], rest[1]
        first = sides[_C_LIMB, _C_LEVEL]
        letter = np.where(_C_LIMB == 0, nxt[_C_LEVEL], (first + _C_DELTA) & 3)
        total = np.where(_C_LIMB == 0, start[_C_LEVEL], (start[_C_LEVEL] + _C_SUMS[first, _CODES]) & 3)
        hit = cache[k] = ((letter * 4 + total) * _RAMP).astype(np.intp)
    return hit


# ── The three paintings ─────────────────────────────────────────────────────────────────────────


def _painting(rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Generator of each of the 16 limb labels when the tree is read with `rank` generators, and which limbs are drawn into forks."""
    gen = np.zeros(16, np.intp)
    fused = np.zeros(16)
    for label in range(16):
        letter, total = divmod(label, 4)
        kind = letter & 1
        edge = total if letter < 2 else (total - 1) % 4  # an inverse letter runs its edge backwards
        if rank == 2:
            gen[label] = kind
        elif rank == 3:  # exponent sum modulo 2: the edge a from even to odd joins the two sheets
            fused[label] = float(kind == 0 and edge % 2 == 0)
            gen[label] = 0 if kind == 0 else 1 + edge % 2
        else:  # exponent sum modulo 4: three edges a join the four sheets
            fused[label] = float(kind == 0 and edge < 3)
            gen[label] = 0 if kind == 0 else 1 + edge
    return gen, fused


_PAINT = {rank: _painting(rank) for rank in (2, 3, 5)}
_Q = (np.arange(_RAMP) + 0.5) * (_QMAX / _RAMP)


def _rank(slot: int) -> int:
    """Generators the tree is read with during a slot: 2 and 3 in turn, and now and then 5."""
    if _h01("five", slot) < 0.25 and _h01("five", slot - 1) >= 0.25:
        return 5
    return 2 + slot % 2


def _hues(slot: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Hue of each of the 16 limb labels during a slot, which limbs are drawn into forks, and the hue of the night.

    A Haar unitary is spread evenly round the circle, so the generators sit as far apart as the wheel allows:
    a complementary pair, a triad, or a pentad taken in pentagram order (steps of 144 degrees). The whole
    wheel turns one golden angle at each regrouping, nudged by the least turn that keeps every generator
    out of the green (navier_turing's inks, and harsh on LEDs). The night sits halfway between two
    neighbouring generators (a halfway point out of the green, chosen by hash), so it is never a limb's hue.
    """
    rank = _rank(slot)
    gen, fused = _PAINT[rank]
    step = 144.0 if rank == 5 else 360.0 / rank
    nudge = np.array(sorted(range(-36, 37), key=abs), dtype=np.float64)
    hues = (slot * _GOLDEN + nudge[:, None] + step * np.arange(rank)) % 360.0
    clear = ~np.any(np.abs(hues - _GREEN) < _GREEN_HALF, axis=1)
    pick = hues[int(np.argmax(clear))]  # a pentad's gaps of 72 degrees always leave room for the green band
    halves = (pick[0] + 180.0 / rank + 360.0 / rank * np.arange(rank)) % 360.0
    halves = halves[np.abs((halves - _GREEN + 180.0) % 360.0 - 180.0) >= _GREEN_HALF]
    night = halves[int(_h01("night", slot) * len(halves))]
    return np.roll(pick, int(_h01("first", slot) * rank))[gen], fused, float(night)


def _palette(slot: int, halo: float) -> np.ndarray:
    """Colours of the 16 limb labels from a limb's axis out to the night, at _MIXES even steps from the last slot's painting to this one's."""
    key = (slot, halo)
    hit = _LIVE.get("palette")
    if hit is None or hit[0] != key:
        hue0, fused0, night0 = _hues(slot - 1)
        hue1, fused1, night1 = _hues(slot)
        mix = np.linspace(0.0, 1.0, _MIXES)[:, None]
        turn = lambda a, b: a + mix * ((b - a + 180.0) % 360.0 - 180.0)  # noqa: E731  every hue turns the short way round
        hue = turn(hue0, hue1)[:, :, None]
        night_hue = turn(night0, night1)[:, :, None]  # one night hue per mix, shape (_MIXES, 1, 1)
        fused = (fused0 + mix * (fused1 - fused0))[:, :, None, None]
        wide = 1.3 + 0.8 * halo  # radii at which a limb's glow has fallen to the level of its surroundings
        level = (_AROUND + (1.0 - _AROUND) * (1.0 - _ss(0.6, wide, _Q)) ** 1.5)[:, None]
        spine = _ss(0.5, 0.15, _Q)[:, None]  # a limb is hottest along its axis
        night = _at_hue(night_hue) * _FLOOR
        away = _ss(wide - 0.2, wide + 0.8, _Q)[:, None]  # far from every limb the light is the night colour
        limb = _at_hue(hue) * np.ones_like(_Q)[:, None]
        limb = (limb + (_WHITE - limb) * 0.15 * spine) * level
        limb = limb + (night - limb) * away
        # A limb drawn into a fork keeps its shape and gives up its colour: it takes the colour of the night, with a
        # white thread from fork to fork along its axis.
        drawn = _at_hue(night_hue) * level
        drawn = drawn + (night - drawn) * away
        drawn = drawn + (_WHITE - drawn) * 0.9 * spine
        hit = _LIVE["palette"] = (key, (limb + (drawn - limb) * fused).reshape(-1, 3).astype(np.float32))
    return hit[1]


# ── The venue ───────────────────────────────────────────────────────────────────────────────────


def _corners(p: np.ndarray, reach: float) -> list[np.ndarray]:
    """Cut the venue into corners no wider than `reach`, each cut made across a corner's long way at its emptiest place."""
    out, stack = [], [np.arange(len(p))]
    while stack:
        idx = stack.pop()
        d = p[idx] - np.median(p[idx], axis=0)
        if len(idx) >= 2 * _LEAST and np.percentile(np.linalg.norm(d, axis=1), 85) > reach:
            s = d @ np.linalg.eigh(d.T @ d)[1][:, -1]
            edges = np.linspace(*np.percentile(s, [15, 85]), 25)
            j = int(np.argmin(np.histogram(s, edges)[0]))
            low = s < (edges[j] + edges[j + 1]) / 2.0
            if min(low.sum(), (~low).sum()) >= _LEAST:
                stack += [idx[low], idx[~low]]
                continue
        out.append(idx)
    return out


def _build(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    n = len(pts)
    p64 = pts.astype(np.float64)
    tree = cKDTree(p64)
    near = tree.query(p64, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    counts = np.asarray(tree.query_ball_point(p64, 6.0 * pitch, return_length=True), dtype=np.float32)
    v = np.zeros((n, 3))
    far = np.zeros(n, np.float32)
    # Every corner of the venue holds the whole tree again, at the corner's own size and about its own heart.
    for idx in _corners(p64, _REACH * pitch):
        q = p64[idx]
        heart = np.percentile(q, [5.0, 95.0], axis=0).mean(axis=0)  # the middle of the corner's extent, not of its LEDs
        d = q - heart
        out = np.linalg.norm(d, axis=1)
        wide = max(float(np.percentile(out, 85)), 0.4 * _REACH * pitch)
        size = _SIZE * wide
        far[idx] = np.minimum(out / (1.6 * wide), 1.0)
        # The zoom turns about an axis through the heart that is neither upright nor level: it leans 50 degrees
        # toward the corner's long way, so the form has no face and no side.
        long = np.linalg.eigh(d[:, [0, 2]].T @ d[:, [0, 2]])[1][:, -1]
        long = long * np.sign(long[np.argmax(np.abs(long))])  # an eigenvector has no sign of its own
        lean = math.radians(50.0)
        want = np.array([math.sin(lean) * long[0], math.cos(lean), math.sin(lean) * long[1]])
        cross = np.cross(_AXIS, want)
        turn = _rot(cross / max(np.linalg.norm(cross), 1e-9), math.atan2(np.linalg.norm(cross), float(_AXIS @ want)))
        v[idx] = d @ turn / size
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    return {
        "key": key,
        "v": v,  # each LED in the frame of its corner's journey, with the eye at the origin
        "far": far,  # how far each LED is from the heart of its corner, 0 to 1
        "q1": np.zeros((_PHASES, n), np.float32),
        "q2": np.zeros((_PHASES, n), np.float32),
        "c1": np.zeros((_PHASES, n), np.uint16),
        "c2": np.zeros((_PHASES, n), np.uint16),
        "knot": np.zeros((_PHASES, n), np.float32),
        "done": np.zeros(_PHASES, bool),
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0))[:, None],
    }


def _row(topo: dict[str, Any], i: int) -> None:
    """Fill one row of the venue's tables."""
    if not topo["done"][i]:
        topo["q1"][i], topo["q2"][i], topo["c1"][i], topo["c2"][i], topo["knot"][i] = _phase(topo["v"], i / _PHASES)
        topo["done"][i] = True


def _flow(tt: float) -> tuple[int, float, float]:
    """The slot, the seconds into it, and how many forks the journey has passed. It slows to half while the tree is repainted."""
    slot = math.floor(tt / _SLOT_S)
    into = tt - slot * _SLOT_S
    held = min(into, _HOLD_S) / _HOLD_S
    lost = _LOST_S * (slot + held - math.sin(_TWO_PI * held) / _TWO_PI)
    return slot, into, (tt - lost) / _STEP_S  # float64: the fork number is unbounded, its fraction stays exact


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render One Free Factor onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    knots = float(np.clip(params.get("knots", DEFAULTS["knots"]), 0.0, 1.5))
    halo = float(np.clip(params.get("halo", DEFAULTS["halo"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t))

    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
    topo = _LIVE.get("topo")
    if topo is None or topo["key"] != key:
        topo = _LIVE["topo"] = _build(pts, key)
        # The rows fill in the background, so no frame waits for more than the two rows it needs.
        threading.Thread(target=lambda rows=topo: [_row(rows, i) for i in range(_PHASES)], daemon=True).start()

    slot, into, u = _flow(tt)
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    # Lean into the next fork on the beat without changing the painting schedule.
    u += 0.05 * beat + 0.026 * wake + 0.10 * swell
    k = math.floor(u)
    f = (u - k) * _PHASES
    i = min(int(f), _PHASES - 1)
    w = np.float32(f - i)
    j = (i + 1) % _PHASES
    _row(topo, i)
    _row(topo, j)

    # ── The tree: how far each LED is from its two nearest limbs and from its fork, and which limbs those are ──
    u0, u1 = np.float32(1.0) - w, w
    near = topo["q1"][i] * u0 + topo["q1"][j] * u1
    next_ = topo["q2"][i] * u0 + topo["q2"][j] * u1
    knot = topo["knot"][i] * u0 + topo["knot"][j] * u1
    # Where two limbs are equally near, the LED takes half of each colour, so no edge between limbs is hard.
    share = np.clip((next_ - near) * np.float32(1.0 / _FEATHER), 0.0, 1.0)
    share = (np.float32(0.5) - np.float32(0.5) * share * share * (3.0 - 2.0 * share))[:, None]
    scale = np.float32(_RAMP / _QMAX)
    if wake:
        # After the fork turns, its coloured limbs unfurl toward their tips.
        scale = scale / (np.float32(1.0) + np.float32(0.16 * wake) * topo["far"])
    at1 = np.minimum((near * scale).astype(np.intp), _RAMP - 1)
    at2 = np.minimum((next_ * scale).astype(np.intp), _RAMP - 1)
    # Which limb is which is a whole number, so it is read at both rows and the colours are blended.
    # The last row hands over to the first row of the next step.
    here, there = _labels(k), _labels(k + (j == 0))
    cells = (
        (at1 + here.take(topo["c1"][i]), (1.0 - share) * u0),
        (at1 + there.take(topo["c1"][j]), (1.0 - share) * u1),
        (at2 + here.take(topo["c2"][i]), share * u0),
        (at2 + there.take(topo["c2"][j]), share * u1),
    )

    # ── The painting. In a regrouping the new one spreads outward from the heart of each corner ──
    table = _palette(slot, halo)
    block = 16 * _RAMP

    def paint(first: Any) -> np.ndarray:
        rgb = table.take(cells[0][0] + first, axis=0) * cells[0][1]
        for at, weight in cells[1:]:
            rgb += table.take(at + first, axis=0) * weight
        return rgb

    if into < _HOLD_S:
        front = np.float32((1.0 + _BAND) * _ss(0.08 * _HOLD_S, 0.92 * _HOLD_S, into))
        mix = np.clip((front - topo["far"]) * np.float32(1.0 / _BAND), 0.0, 1.0)
        mix = mix * mix * (3.0 - 2.0 * mix) * np.float32(_MIXES - 1)
        low = np.minimum(mix.astype(np.intp), _MIXES - 2)
        rgb = paint(low * block)
        rgb += (paint((low + 1) * block) - rgb) * (mix - low)[:, None]
    else:
        rgb = paint((_MIXES - 1) * block)
    if knots > 0.01:
        bass, _, _ = params.get("_audio", (0.0, 0.0, 0.0))
        if bass or treble:
            knot *= np.float32(1.0 / (1.0 + 0.06 * bass + 0.24 * treble))
        glow = (np.float32(min(1.0, knots / 0.6) * 0.95) * np.exp(-np.square(np.square(knot))))[:, None]  # a sharp-edged knot: white inside, little grey at its rim
        rgb += (_WHITE - rgb) * glow

    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # No LED is near black on the rig (about 15% master): its brightest channel is lifted to at least 56, keeping its hue.
    top = out.max(axis=1, keepdims=True)
    out = out * np.maximum(np.float32(1.0), np.float32(56.0) / np.maximum(top, np.float32(0.5)))
    # Channels never rest inside the dither band: below 4 is off, above it at least 8.
    out = np.where(out < 4.0, np.float32(0.0), np.maximum(out, np.float32(8.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
