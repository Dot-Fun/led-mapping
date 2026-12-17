"""Rank and Phantom: a local verdict turns loose pearls into the rational points of an elliptic curve.

Source: github.com/openai/math, family 002, "The full BSD formula from low Selmer corank" (three
manuscripts, October 2026, machine-written and not yet checked by anyone outside; read here as raw
research data).

What the result unlocks. For a cubic y^2 = x^3 + ax + b, a finite "descent" at one prime lists
candidates for rational solutions. It cannot tell a real solution from a phantom: a candidate that
passes every local test and comes from no solution (the Tate-Shafarevich group, Sha). The papers
claim: if the descent at any one prime leaves at most one independent candidate, that candidate is
real, the phantoms are finite, and their number is exactly the one the L-function gives (the full
Birch and Swinnerton-Dyer formula). If that holds, the conjectural Sha columns of curve tables
become theorems for those curves and for a density-one set of twists of every curve, and every
prime that is 4, 7 or 8 mod 9 is a sum of two rational cubes. It stays inside mathematics.

What each part of the picture is:

  * The venue is the curve. The complex points of an elliptic curve form a torus, and the mode lays
    one through the main mass of LEDs: an angle round the vertical axis and an angle round a core
    circle at mid height. Bodies of light live on that torus. The group law of the curve is rigid
    rotation of the torus, so everything known turns round the axis and rolls round the core.
  * Pearls are the candidates of the descent. They wander, each on its own path. Each is azure or
    rose by chance, and the colour says nothing: nobody can tell a point from a phantom.
  * The outlying fixtures are the primes. Each also shows the whole torus unrolled along its own
    length, so every body travels along it as a bead: the local picture of the curve at one prime.
    Each curve (170 s) reads its descent at one of them. That fixture speaks: a gold runner on its
    wire. For corank one it runs the whole wire and leaves at the far end. For corank zero it
    turns and comes home.
  * Certainty then spreads from that real place through the whole venue. The night behind it turns
    from deep blue to azure, and each pearl it reaches takes its true form.
  * Corank one: the real pearls lock onto a tilted ring (the real points of the curve are a circle
    inside the torus) and turn gold, and a coral thread draws that ring through the venue so the eye
    joins the points round it. They are P, 2P, 3P, ... and one step is a golden angle along
    the ring, so the ring never closes and each new point lands in a widest gap. A new multiple
    is born every 6 s, without end, so about three points show at once. Older points cool and shrink
    within about 20 s, because the height of nP grows
    like n^2: the numbers that write the point down get long.
  * Corank zero: the real pearls close into a finished crown of m gold points, the torsion points.
    One addition after another hops round the crown and returns to where it started. Nothing new
    is born.
  * Phantoms turn pale and smaller, take their places on a 2 by 2 grid (Sha has square order), are
    counted once in turn, and never join the gold.
  * Half of all curves get corank one. The coin is a prime drawn for the curve: primes that are 4,
    7 or 8 mod 9 (sums of two cubes by the Sylvester corollary) are half of all primes, the density
    one half that the twist corollary gives each rank.

Colour, in OKLCh and linear light (the controllers run with gamma correction off). Three anchors
stand at successive golden-angle steps of hue, like three leaves on one stem: gold 85 for a proved
point, azure 222.5 toward which the night turns where things are known, rose 360 for a candidate.
The night stays in the blue to azure arc: deep blue while nothing is known, azure where it is. It is
dark against the bodies, about a quarter of their drive, so every body stands on it. Gold runs at full drive only: toward its edge a
body's hue leaves gold at once through coral and rose into the night, and so does a point as it
ages. A pearl has a white core. It loses the white before it turns gold, so it never passes
through beige. Palettes change by rotating hue, never by fading RGB. The bodies share one amount of
light: when they are few or dim, or stand among few strands, they are larger, and when they are
many, smaller. The dark ground makes up what little it can, so the venue holds a steady level.

Golden ratio: the step between successive points is a golden angle along the ring (the three-gap
theorem puts each new point in a widest gap), the hue anchors are golden angles apart, the turn (55
s) and the roll (89 s) have periods in ratio phi, the pearls wander on pairs of cycles phi apart,
and the primes are visited a golden step apart.

Nothing loops. Time is the wall clock, curves are numbered by an integer that never wraps, and
every phase is reduced in float64. No part of the picture is a function of height or of a place to
stand: bodies are round, and they move along both angles of the torus. Strands that stand outside
the torus or above it are drawn in toward it, so the bodies reach every strand.

Scan data: none is needed. The fixtures come from controller names and positions. A venue with
one fixture only reads its descents at five points round it, a golden angle apart.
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

NAME = "Rank and Phantom"
DESCRIPTION = (
    "Loose pearls of light wander the site. Then one fixture speaks, order spreads from it, and the pearls lock "
    "into a ring that turns as one body: some turn gold and multiply round the ring, each new one landing in "
    "the widest gap, and the pale ones are counted and left behind. Never repeats."
)
DEFAULTS = {
    "speed": 1.0,
    "wander": 0.6,
    "glow": 0.5,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_GOLDEN_ANGLE = 360.0 / _PHI**2  # 137.5 degrees
# The geometry cache lives here, not in ctx.state: Studio clears ctx.state each time a controller drops.
_LIVE: dict[str, Any] = {}

_EPOCH_S = 170.0  # one curve
_BEAT_S = 6.0  # a new multiple of P
_TURN_S = 55.0  # once round the vertical axis
_ROLL_S = _TURN_S * _PHI  # once round the core circle
_SPREAD_S = 8.0  # certainty crosses the venue
_SETTLE_S = 10.0  # a pearl that certainty has reached takes its place
_RING, _GHOSTS = 7, 4  # bodies a curve can hold: points on the ring, phantoms on the grid
_FIRST = 4  # multiples of P that the descent already lists

_HUE_GOLD = 85.0
_HUE_ROSE = _HUE_GOLD + 2.0 * _GOLDEN_ANGLE  # 360
_HUE_AZURE = _HUE_GOLD + _GOLDEN_ANGLE  # 222.5
_HUE_PALE = 290.0  # a phantom, once told apart
_HUE_OPEN = 260.0  # deep blue: the night while nothing is known
_HUE_KNOWN = _HUE_AZURE + 22.0  # azure: the night where things are known
_HUE_EDGE = 305.0  # the edge of every body
_NIGHT = 0.24  # the ground: about a quarter of a body's drive, in blue, the complement of the gold points
_SPAN = 0.45  # a fixture shows this share of a turn each side of its middle
_BEAD = 0.065  # half the length of a bead on a fixture, in turns
_BEAD_Q = 1.0 / (2.0 * math.pi**2 * _BEAD**2)  # 1 - cos of an angle, times this, is its square in bead lengths
_LIGHT = 2.4  # the light that the bodies share: the sum over bodies of size cubed times mean colour level
_LOOP = 96  # places along the ring at which its thread is drawn
_THREAD, _THICK = 0.55, 0.40  # the ring's thread: its drive, and its half-width in body radii
_GRID = (48, 24)  # places on the torus where the mode counts the LEDs a body would hold
_OBLATE = 0.8  # height of a body over its width

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """1,440 colours at even steps of OKLCh hue, as linear RGB: the most saturated light at each hue.

    Hues lighter than `lightness` are driven lower, so cyan and yellow do not outshine blue and rose.
    """
    t = np.linspace(0.0, 6.0, 8640, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(1440) * 0.25
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1).astype(np.float32)


_VIVID = _wheel(0.86)
_THREAD_RGB = _VIVID[int((_HUE_ROSE + 30.0) * 4.0) % 1440]  # coral, between the rose of a candidate and the gold of a point
# A body from its edge (0) to its centre (1): how far its hue has come from the night, its level, its white core.
_W = np.linspace(0.0, 1.0, 64)
_BODY_HUE = np.clip(_W / 0.6, 0.0, 1.0) ** 0.8
_BODY_LEVEL = np.clip(_W / 0.7, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(_W / 0.7, 0.0, 1.0))
_BODY_CORE = np.clip((_W - 0.45) / 0.45, 0.0, 1.0)
_BODY_CLEAR = (1.0 - _BODY_LEVEL).astype(np.float32)


def _h01(tag: str, k: int) -> float:
    """Hash of an integer counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _ease(x: Any) -> Any:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@functools.lru_cache(maxsize=16)
def _curve(k: int) -> dict[str, Any]:
    """The curve of epoch k: its corank, its torsion, its phantoms, and when and where its descent is read."""
    m = (5 + int(_h01("prime", k) * 999_983)) | 1
    while any(m % d == 0 for d in range(3, math.isqrt(m) + 1, 2)):
        m += 2
    one = m % 9 in (4, 7, 8)  # these primes are sums of two rational cubes: corank one
    ring = _FIRST if one else 4 + int(_h01("torsion", k) * 3.0)  # a crown of 4 to 6 torsion points
    ghosts = _GHOSTS if _h01("sha", k) < 0.7 else 0  # Sha of order 4 or 1
    i = np.arange(_RING + _GHOSTS)
    h = np.array([[_h01(f"pearl{c}", k * 64 + int(j)) for j in i] for c in range(6)])
    tilt = _h01("tilt", k)
    # Where each pearl belongs, as two torus angles in turns. Points: on the ring, a golden step apart for corank
    # one, evenly for torsion. Phantoms: on a 2 by 2 grid of the whole torus, set off from the ring.
    along = np.mod(i / _PHI, 1.0) if one else i / ring
    home = np.stack([along, along + tilt], axis=1)
    home[_RING:] = np.array([[0.125, 0.375], [0.625, 0.375], [0.125, 0.875], [0.625, 0.875]]) + [0.0, tilt]
    return {
        "one": one, "ring": ring, "ghosts": ghosts, "home": home,
        "verdict": (k + 0.10 + 0.06 * _h01("verdict", k)) * _EPOCH_S,
        "place": math.fmod(k / _PHI, 1.0), "period": 55.0 + 34.0 * h[0], "phase": h[1:5],
        # An undecided pearl is azure or rose by chance. Its colour says nothing about what it will turn out to be.
        "hue": np.where(h[5] < 0.5, _HUE_AZURE, _HUE_ROSE),
    }  # fmt: skip


def _spots(geo: dict[str, Any], theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Points of the torus, from two angles in turns, as places in the venue."""
    ring = 0.72 + 0.30 * np.cos(_TWO_PI * phi)
    plan = geo["centre"] + (ring * np.cos(_TWO_PI * theta))[:, None] * geo["axes"][:, 0] + (ring * np.sin(_TWO_PI * theta))[:, None] * geo["axes"][:, 1]
    return np.stack([plan[:, 0], geo["y_mid"] + 1.05 * geo["height"] * np.sin(_TWO_PI * phi), plan[:, 1]], axis=1)


def _arrival(geo: dict[str, Any], k: int) -> np.ndarray:
    """When certainty reaches each pearl of curve k, as a share of its way across the venue."""
    hit = geo["arrival"].get(k)
    if hit is None:
        c = _curve(k)
        place = geo["places"][int(c["place"] * len(geo["places"]))]
        at = _spots(geo, c["home"][:, 0] + math.fmod(c["verdict"] / _TURN_S, 1.0), c["home"][:, 1] + math.fmod(c["verdict"] / _ROLL_S, 1.0))
        if len(geo["arrival"]) > 8:
            geo["arrival"].clear()
        hit = geo["arrival"][k] = np.minimum(np.linalg.norm(at - place["at"], axis=1) / place["scale"], 1.0)
    return hit


def _build(pts: np.ndarray, names: list[str] | None, led_index: Any, key: bytes) -> dict[str, Any]:
    n = len(pts)
    p64 = pts.astype(np.float64)
    plan, y = p64[:, [0, 2]], p64[:, 1]
    # The main mass of LEDs: its centre, its two plan axes and its height. The torus goes through it.
    centre = np.median(plan, axis=0)
    for _ in range(4):
        d = np.linalg.norm(plan - centre, axis=1)
        core = d <= np.percentile(d, 60.0)
        centre = plan[core].mean(axis=0)
    span = max(float(np.ptp(p64, axis=0).max()), 1e-6)
    lam, vec = np.linalg.eigh(np.cov(plan[core].T)) if core.sum() > 2 else (np.zeros(2), np.eye(2))
    semi = np.maximum(2.0 * np.sqrt(np.maximum(lam, 0.0)), 0.08 * span)
    y_mid = float(np.median(y[core]))
    height = max(0.5 * float(np.percentile(y[core], 92.0) - np.percentile(y[core], 8.0)), 0.3 * float(semi.min()))
    pq = (plan - centre) @ vec / semi
    out = np.hypot(pq[:, 0], pq[:, 1])
    theta = np.arctan2(pq[:, 1], pq[:, 0])

    # Places: fixtures that stand outside the main mass. Each is a prime at which a descent can be read.
    places = []
    wire = np.zeros(n)
    if names is not None and len(names) == n:
        arr = np.asarray(names)
        order = np.asarray(led_index) if led_index is not None and len(led_index) == n else np.arange(n)
        for name in sorted(set(names)):
            idx = np.flatnonzero(arr == name)
            if len(idx) >= 20 and np.mean(out[idx] > 1.3) >= 0.5:
                idx = idx[np.argsort(order[idx], kind="stable")]
                wire[idx] = np.arange(len(idx)) / (len(idx) - 1.0)
                places.append({"idx": idx, "at": p64[idx].mean(axis=0)})
    if not places:  # one fixture only: read the descent at five points round it, a golden angle apart
        for j in range(5):
            a = j * math.radians(_GOLDEN_ANGLE)
            at = centre + 1.5 * (math.cos(a) * semi[0] * vec[:, 0] + math.sin(a) * semi[1] * vec[:, 1])
            places.append({"idx": np.zeros(0, np.intp), "at": np.array([at[0], y_mid - height, at[1]])})
    for place in places:
        d = np.linalg.norm(p64 - place["at"], axis=1)
        place["scale"] = max(float(np.percentile(d, 98.0)), 1e-6)
        place["far"] = (d / place["scale"]).astype(np.float32)
        place["wire"] = wire[place["idx"]].astype(np.float32)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    radius = 0.42 * math.sqrt(semi[0] * semi[1])  # of a body: a large share of the forest, about 0.6 units across

    # Each fixture outside shows the whole torus, unrolled along the fixture's own length: every body travels along
    # it as a bead, and moves across it as the torus rolls. This is the local picture at one prime. `bead` holds,
    # for each of its LEDs, the place along the fixture as an angle and the place across it in body radii, in the
    # form that gives the squared distance to every body in one matrix product.
    bead = np.zeros((n, 5))
    for place in places:
        idx = place["idx"]
        if len(idx) < 3:
            continue
        loc = p64[idx] - np.median(p64[idx], axis=0)
        frame = np.linalg.eigh(np.cov(loc.T))[1]
        frame = frame * np.sign(frame[np.abs(frame).argmax(axis=0), np.arange(3)])  # the sign of an axis is arbitrary
        along, side, lift = (loc @ frame[:, j] for j in (2, 1, 0))
        reach = max(float(np.percentile(np.abs(along), 95.0)), 1e-6)
        wrap = _SPAN / (_BEAD * reach)  # body radii for each unit of length along the fixture
        thick = min(wrap, 0.7 / max(float(np.percentile(np.hypot(side, lift), 95.0)), 1e-6))
        arc = _TWO_PI * (_SPAN * np.clip(along / reach, -1.1, 1.1) + math.fmod(len(idx) / _PHI, 1.0))
        side, lift = side * thick, lift * thick
        if len(np.unique(np.floor(np.mod(theta[idx] / _TWO_PI, 1.0) * 16.0))) >= 11:
            # A fixture that runs round the main mass shows each body at its true bearing, while the body is low.
            arc, side, lift = theta[idx], 0.0 * side, 0.5 * np.clip((y[idx] - y_mid) / height, -1.0, 1.0)
        bead[idx] = np.stack([np.cos(arc), np.sin(arc), side, lift, side**2 + lift**2 + 0.25 + _BEAD_Q], axis=1)
    wired = np.concatenate([p["idx"] for p in places])
    # Strands that stand outside the torus or above it are drawn in toward it, so the bodies reach every strand.
    pull = 0.8 + 0.5 * np.tanh((np.maximum(out, 0.8) - 0.8) / 0.5)
    near_plan = centre + ((pq * (pull / np.maximum(out, 0.8))[:, None]) * semi) @ vec.T
    up = (y - y_mid) / height
    near_y = y_mid + height * np.sign(up) * (0.8 + 0.4 * np.tanh((np.maximum(np.abs(up), 0.8) - 0.8) / 0.4))
    near_y = np.where(np.abs(up) > 0.8, near_y, y)
    # Distances are measured with heights stretched: a body is flatter than it is wide.
    stand = np.stack([near_plan[:, 0], near_y / _OBLATE, near_plan[:, 1]], axis=1)
    stand = stand.astype(np.float32)
    # How many LEDs a body holds at each place on the torus, against the mean: a body among many strands is drawn
    # smaller than one among few, so the venue's level does not follow the bodies round.
    turn, roll = np.meshgrid(np.arange(_GRID[0]) / _GRID[0], np.arange(_GRID[1]) / _GRID[1], indexing="ij")
    frame = {"centre": centre, "axes": vec * semi, "y_mid": y_mid, "height": height}
    at = (_spots(frame, turn.ravel(), roll.ravel()) / [1.0, _OBLATE, 1.0]).astype(np.float32)
    held = np.clip(1.0 - (np.einsum("ij,ij->i", stand, stand)[:, None] + np.einsum("ij,ij->i", at, at)[None, :] - 2.0 * (stand @ at.T)) / radius**2, 0.0, 1.0).sum(axis=0)
    crowd = np.clip(held / max(float(held.mean()), 1e-9), 0.3, 3.0).reshape(_GRID)
    # Damp only clusters far denser than the venue's median, so ordinary strands keep a gain of exactly 1.
    gain = np.ones(n)
    for r in (0.5 * radius, 2.5 * pitch):
        counts = np.asarray(tree.query_ball_point(pts, r, return_length=True), dtype=np.float64)
        gain = np.minimum(gain, np.clip((2.5 * max(1.0, float(np.median(counts))) / counts) ** 1.5, 0.15, 1.0))

    f32 = np.float32
    return {
        "key": key, "ref": None, "pts": stand, "sq": np.einsum("ij,ij->i", stand, stand), "arrival": {},
        "centre": centre, "axes": vec * semi, "y_mid": y_mid, "height": height, "radius": radius, "places": places,
        "crowd": crowd,
        "cos": np.cos(theta).astype(f32), "sin": np.sin(theta).astype(f32),
        "wired": wired, "bead": bead[wired].astype(f32),
        "gain255": (gain * 255.0).astype(f32)[:, None], "share": (gain / (3.0 * n)).astype(f32),
    }  # fmt: skip


def _cast(geo: dict[str, Any], k: int, tt: float, wander: float) -> tuple[np.ndarray, ...] | None:
    """The bodies of curve k at tt: two torus angles in turns, size, lock, and what kind of light each is."""
    c = _curve(k)
    start = k * _EPOCH_S
    env = float(_ease((tt - start + 10.0) / 10.0) * (1.0 - _ease((tt - start - _EPOCH_S + 8.0) / 10.0)))
    if env <= 0.0:
        return None
    slot = np.arange(_RING + _GHOSTS)
    since = tt - c["verdict"]  # seconds since the descent was read
    lock = _ease((since - _SPREAD_S * _arrival(geo, k)) / _SETTLE_S)  # certainty reaches each pearl when it gets there
    size = np.where(slot < _RING, slot < c["ring"], slot - _RING < c["ghosts"]).astype(np.float64)
    home = c["home"]
    warm = lock.copy()  # 0 rose, 1 gold
    core = np.zeros(len(slot))  # white at the centre
    ring = slot < _RING
    if c["one"]:
        # P, 2P, 3P, ... Slot j holds the newest multiple n with n = j mod 7. A point is gone before its slot is due again.
        newest = _FIRST + math.floor(max(since - _SPREAD_S - _SETTLE_S, 0.0) / _BEAT_S)
        n = newest - np.mod(newest - slot, _RING)
        born = _SPREAD_S + _SETTLE_S + (n - _FIRST) * _BEAT_S  # seconds after the verdict. The first four are older than it.
        age = np.maximum(since - born, 0.0) / _BEAT_S * lock
        home = np.where(ring[:, None], np.mod(n / _PHI, 1.0)[:, None] + [0.0, home[0, 1] - home[0, 0]], home)
        grown = np.where(n > _FIRST, _ease((since - born) / _BEAT_S), 1.0) * (1.0 - _ease((age - 1.0) / 2.5))
        size = np.where(ring, (n >= 1) * grown, size)
        warm = np.where(ring, lock * (1.0 - _ease((age - 0.8) / 2.0)), warm)
    else:
        # Torsion: m points that close the ring. One addition after another hops round and comes back to the start.
        hop = (since - _SPREAD_S - _SETTLE_S) / 2.0
        turn = np.mod(hop - slot, c["ring"])
        core = np.where(ring & (hop > 0.0), 0.35 * np.sin(np.pi * np.clip(turn, 0.0, 1.0)) ** 2, 0.0)
    # Phantoms: pale, smaller, on their grid, and counted once in turn.
    g = np.clip(slot - _RING, 0, _GHOSTS - 1)
    count = np.sin(np.pi * np.clip((since - _SPREAD_S - _SETTLE_S - 2.0 * g) / 2.0, 0.0, 1.0)) ** 2
    size = size * np.where(ring, 0.85 + 0.15 * lock, 0.85 - 0.4 * lock + 0.15 * count)  # all pearls are alike until then
    warm = np.where(ring, warm, 0.0)
    pale = np.where(ring, 0.0, lock)  # 1: a phantom that has been told apart

    # Each pearl wanders round its own place on two cycles a golden ratio apart, until certainty reaches it.
    free = (1.0 - lock) * wander
    drift = [
        np.sin(_TWO_PI * (np.mod(tt / c["period"], 1.0) + c["phase"][2 * a])) + 0.6 * np.sin(_TWO_PI * (np.mod(tt / (c["period"] * _PHI), 1.0) + c["phase"][2 * a + 1]))
        for a in range(2)
    ]
    theta = home[:, 0] + math.fmod(tt / _TURN_S, 1.0) + 0.10 * free * drift[0]
    phi = home[:, 1] + math.fmod(tt / _ROLL_S, 1.0) + 0.10 * free * drift[1]
    live = size * env > 1e-3
    # The ring itself, the real points of the curve, shows as soon as its points lock onto it.
    hold = env * float(np.mean(lock[ring & (slot < c["ring"])]))
    return theta[live], phi[live], (size * env)[live], lock[live], warm[live], pale[live], core[live], c["hue"][live], (home[0, 1] - home[0, 0], hold)


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Rank and Phantom onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    wander = float(np.clip(params.get("wander", DEFAULTS["wander"]), 0.0, 1.5)) / 0.6
    night = _NIGHT * float(np.clip(params.get("glow", DEFAULTS["glow"]), 0.2, 1.0)) / 0.5  # how bright the ground is
    bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    tt = _EXTRAS.show_time(float(t))
    f32 = np.float32

    geo = _LIVE.get("geo")
    if geo is None or geo["ref"] is not xyz:
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        names = getattr(ctx, "controller_names", None)
        names = list(names) if names is not None and len(names) == n else None
        key = hashlib.blake2b(pts.tobytes() + repr(names).encode(), digest_size=8).digest()
        if geo is None or geo["key"] != key:
            geo = _LIVE["geo"] = _build(pts, names, getattr(ctx, "led_indices", None), key)
        geo["ref"] = xyz

    k = math.floor(tt / _EPOCH_S)
    curve = _curve(k)
    place = geo["places"][int(curve["place"] * len(geo["places"]))]
    since = tt - curve["verdict"]
    left = (k + 1) * _EPOCH_S - tt  # seconds until this curve gives way to the next

    # ── The night: deep blue while nothing is known, azure behind the spreading certainty ──
    reach = f32(since / _SPREAD_S) - place["far"]  # in crossings of the venue: above 0 once certainty has arrived
    known = _ease(reach * f32(_SPREAD_S / 4.0)) * f32(1.0 - _ease(1.0 - (left - 2.0) / 10.0))
    slow = _TWO_PI * math.fmod(tt / 233.0, 1.0)
    tint = f32(math.cos(slow)) * geo["cos"] + f32(math.sin(slow)) * geo["sin"]  # one wide arm with no edge
    hue = f32(_HUE_OPEN) + f32(_HUE_KNOWN - _HUE_OPEN) * known + f32(16.0) * tint
    front = np.exp(-np.square((reach * f32(_SPREAD_S) - f32(2.0)) * f32(1.0 / 1.6)))  # the edge of certainty, as it passes
    rgb = _VIVID.take((hue * f32(4.0)).astype(np.intp) % 1440, axis=0) * (f32(night) * (1.0 + f32(0.2 + 0.06 * mid) * tint + f32(0.15) * front + f32(0.07) * (1.0 - known)))[:, None]

    # ── Bodies: the pearls of this curve, and for a few seconds those of its neighbour in time ──
    casts = [c for c in (_cast(geo, j, tt, wander) for j in (k - 1, k, k + 1)) if c is not None]
    if casts:
        theta, phi, size, lock, warm, pale, core, hue0 = (np.concatenate([c[i] for c in casts]) for i in range(8))
        # Rotate the whole torus so a locked point stays exactly on its thread.
        beat, lift, treble = params.get("_music", (0.0, 0.0, 0.0))
        echo, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
        # Follow a beat around the major circle, then round the tube as the note decays.
        turn = 0.016 * beat + 0.026 * lift
        roll = 0.070 * lift + 0.019 * treble + 0.038 * echo
        theta += turn
        phi += roll
        # Each body's colours from edge to centre. A pearl is azure or rose with a white core. A point loses the white,
        # then turns gold, by rotation of hue through rose. A phantom turns pale violet. Gold is never dim.
        base = hue0 + (np.where(pale > 0.0, _HUE_PALE, _HUE_ROSE) - hue0) * lock
        centre_hue = base + (_HUE_GOLD + 360.0 - base) * _ease((warm - 0.35) / 0.65) - 30.0 * (1.0 - np.minimum(size, 1.0)) * lock * (pale == 0.0)
        white = 0.45 * (1.0 - _ease(lock / 0.6)) + 0.45 * pale + 0.12 * warm + core
        b_hue = _HUE_EDGE + (centre_hue - _HUE_EDGE)[:, None] * _BODY_HUE
        b_rgb = _VIVID.take((b_hue * 4.0).astype(np.intp) % 1440, axis=0) * ((1.0 - 0.5 * pale)[:, None] * _BODY_LEVEL)[..., None]
        b_rgb += (1.0 - b_rgb) * (np.minimum(white, 0.8)[:, None] * _BODY_CORE * _BODY_LEVEL)[..., None]
        b_rgb = b_rgb.astype(f32)

        # The bodies share one amount of light: fewer or dimmer bodies are larger ones, so the venue holds its level.
        gt, gp = np.mod(theta, 1.0) * _GRID[0], np.mod(phi, 1.0) * _GRID[1]
        it, ip = gt.astype(np.intp), gp.astype(np.intp)
        ft, fp = gt - it, gp - ip
        c = geo["crowd"]
        crowd = (
            c[it % _GRID[0], ip % _GRID[1]] * (1.0 - ft) * (1.0 - fp) + c[(it + 1) % _GRID[0], ip % _GRID[1]] * ft * (1.0 - fp)
            + c[it % _GRID[0], (ip + 1) % _GRID[1]] * (1.0 - ft) * fp + c[(it + 1) % _GRID[0], (ip + 1) % _GRID[1]] * ft * fp
        )  # fmt: skip
        # Pass weight across the ring on the return stroke, before sharing out the light.
        size *= 1.0 + 0.13 * (beat - echo) * np.sin(_TWO_PI * theta)
        light = float(np.sum(size**3 * b_rgb.mean(axis=(1, 2)) * crowd))
        swell = float(np.clip((_LIGHT / max(light, 1e-6)) ** (1.0 / 3.0), 0.55, 1.6))
        grow = (1.0 / np.square(np.maximum(size * swell, 0.05))).astype(f32)
        spot = (_spots(geo, theta, phi) / [1.0, _OBLATE, 1.0]).astype(f32)
        d2 = geo["sq"][:, None] + np.einsum("ij,ij->i", spot, spot)[None, :] - f32(2.0) * (geo["pts"] @ spot.T)
        w = 1.0 - d2 * (grow / f32(geo["radius"] ** 2))
        if len(geo["wired"]):
            at = np.stack([-_BEAD_Q * np.cos(_TWO_PI * theta), -_BEAD_Q * np.sin(_TWO_PI * theta), -np.cos(_TWO_PI * phi), -np.sin(_TWO_PI * phi), np.ones(len(size))])
            w[geo["wired"]] = np.maximum(w[geo["wired"]], 1.0 - (geo["bead"] @ at.astype(f32)) * grow)
        w *= _ease(size / 0.7).astype(f32)  # a body that is being born or is leaving shows its edge colours only
        # The ground gives way inside a body, or its blue would wash the gold.
        clear = _BODY_CLEAR.take((np.clip(w.max(axis=1), 0.0, 1.0) * f32(63.0)).astype(np.intp))
        rgb *= clear[:, None]
        ground = float(rgb.sum(axis=1) @ geo["share"])
        for b in range(len(size)):
            col = w[:, b]
            on = np.flatnonzero(col > 0.0)
            if len(on):
                shade = b_rgb[b].take((np.minimum(col[on], f32(1.0)) * f32(63.0)).astype(np.intp), axis=0)
                rgb[on] = np.maximum(rgb[on], shade)
        # The ring: the real points of the curve, one closed loop inside the torus, which every point lies on. A warm
        # thread at under half a point's drive, so the eye joins the points round it as the ring turns.
        loop = np.arange(_LOOP) / _LOOP
        for tilt, hold in (cast[8] for cast in casts):
            if hold > 0.01:
                at = _spots(geo, loop + math.fmod(tt / _TURN_S, 1.0) + turn, loop + tilt + math.fmod(tt / _ROLL_S, 1.0) + roll)
                at = (at / [1.0, _OBLATE, 1.0]).astype(f32)
                d2 = geo["sq"][:, None] + np.einsum("ij,ij->i", at, at)[None, :] - f32(2.0) * (geo["pts"] @ at.T)
                radius = _THICK * geo["radius"] * (1.0 + 0.1 * bass)
                lit = _ease(1.0 - d2.min(axis=1) * f32(1.0 / radius**2)) * f32(_THREAD * hold)
                on = np.flatnonzero(lit > 0.0)
                rgb[on] = np.maximum(rgb[on], _THREAD_RGB * lit[on, None])
        # The ground makes up what the bodies cannot, so the venue holds one level while they come and go.
        bodies = float(rgb.sum(axis=1) @ geo["share"]) - ground
        lift = float(np.clip((0.115 + 0.28 * night - bodies) / max(ground, 1e-6), 0.8, 1.25))
        rgb *= (1.0 + f32(lift - 1.0) * clear)[:, None]

    # ── The prime speaks: one gold runner on the fixture's wire. For corank one it runs the whole wire and leaves
    # at the far end, as a point of infinite order never comes back. For corank zero it turns and comes home. ──
    if len(place["idx"]) and -13.0 < since < 1.0:
        go = (since + 13.0) / 13.0
        head = 1.2 * go if curve["one"] else 0.9 * math.sin(math.pi * min(go, 1.0))
        lit = _ease(1.0 - np.abs(f32(head) - place["wire"]) * f32(1.0 / 0.14)) * f32(_ease((since + 13.0) / 2.0) * (1.0 - _ease(since)))
        hue = f32(_HUE_EDGE) + f32(_HUE_GOLD + 360.0 - _HUE_EDGE) * lit**0.8
        shade = _VIVID.take((hue * f32(4.0)).astype(np.intp) % 1440, axis=0) * lit[:, None]
        rgb[place["idx"]] = np.maximum(rgb[place["idx"]], shade)

    out = np.minimum(rgb * geo["gain255"], f32(255.0))
    # No LED goes dark: the brightest channel of every LED stays at a tenth of full drive or more, even in the dense
    # clusters that are damped against whiteout.
    peak = out.max(axis=1, keepdims=True)
    out = np.where(peak < 26.0, out * (f32(26.0) / np.maximum(peak, f32(1e-6))), out)
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, f32(0.0), np.maximum(out, f32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
