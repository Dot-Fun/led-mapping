"""The Last Carry: a counter on the venue's own tower that ticks finer and finer until it must flow.

Source: github.com/openai/math, family 304, "The Hilbert-Smith conjecture in every finite dimension"
(OpenAI, 2026-09-23, machine-written and not yet checked, read as raw research data).

What the proof unlocks. Until now nobody could rule out that a manifold of dimension four or more has a
compact symmetry made only of hops inside hops with no smallest step: the p-adic integers Z_p, the limit
of the tower Z/p <- Z/p^2 <- Z/p^3 <- ..., acting faithfully (the "adding machine"). The paper claims
this cannot happen in any dimension. If it holds, every locally compact group of symmetries of a manifold
is a Lie group: smooth motion plus finitely many discrete steps. A motion of a manifold that keeps coming
back then has a power that sits in a flow. The unlock stays inside mathematics.

What each part of the picture is in the proof:

  * The manifold is the wire. All LEDs make one closed chain in wiring order, with the fixtures taken in a
    loop round the site.
  * The tower. The chain is cut into p parts, each part into p again, floor by floor (p is 2, 3 or 5).
    Cuts snap to the end of a fixture or of a strand where one is near, so the first floors are groups of
    fixtures, then strands, then short runs of wire. Floor k is the quotient Z/p^k: p^k parts.
  * The adding machine. In every part exactly one of its p children is lit, and every tick the light hops
    to the next child. A hop has no place in between: the light leaves one child as it arrives on the
    next. After the last child it returns to the first, and that is a carry: a moment later the part one
    floor up hops. So the site shows a base-p counter on every floor at once. Each great part is its own
    coset: one machine started at its own hashed number, so its carries climb as one machine's do and the
    great parts carry at different moments. Each part runs its own way along the wire.
  * What shows. On a dark ground, the lit great part and the lit child of every great part are large
    hard-edged regions (whole fixtures and strand groups), so the slow count is a hop of whole fixtures.
    The floors below them light nothing but their pearls: on the last floors the lit child is a pearl at
    full drive on the wire, and each new floor splits the pearls into p smaller ones and ticks quicker.
    These are the small subgroups p^k Z_p: finer and finer hops.
  * The carry made visible. When a floor's light comes back to the first child of its part, a bright
    ripple runs from there over the whole part. The floor above hops a lag later and, if it too comes
    back to its first child, sends a ripple over a part p times longer: wire, strand, fixture.
  * The fixed lattice. The proof fixes a lattice on a rational line before it picks the prime or the
    floor, and a faithful action would need classes smaller than the lattice allows. Here the lattice is
    one pearl of 6 LEDs, the same for every prime. A floor whose pearls would be shorter is refused.
  * The unlock. At the refused floor the machine stops. The pearls fade and the lattice itself shows on
    every wire: long rose beads with white-hot cores at one pitch, the same for every prime. They keep
    the beat of the last tick for a few seconds, then the rests close and all of them run along the wire
    as one smooth current, while the regions melt into long swells with dark between them. What acts on the wire after the last carry
    is a flow. Then the current cools and a new prime starts to count.

Colour. OKLab hue angles in linear light (the controllers run with gamma off). The territory is one wide
arc of the wheel, a golden section of it (222.5 degrees): emerald, cyan, blue, violet, magenta, rose. The
proof needs a wide arc because hue is a place's address in the tower, a p-adic number, written in its
first two digits so that colour lives in large regions: the p great parts take p hues at equal steps (a
pair, a triad or a pentad, up to 150 degrees apart), and each part's children take p shades inside it,
a step smaller by p and by the golden ratio. The ground is each place's own hue at a tenth of full
drive, so every strand keeps a glow and the bright regions stand on dark. A lit region is turned toward
rose. Regions are driven in proportion to the square root of p, so every prime puts about the same light
on the site. The clockwork is cool and the current is hot. A pearl of the count is its own hue at full
drive with a small white core. The current is rose, the last hue of the arc, with a rose-white core.
Nothing in the piece is yellow or gold: the golden angle of the wheel (137.5 degrees) round yellow stays
empty. Each flow keeps half the hues of its own count under the current. The palette moves only by
rotation along the arc.

The golden ratio does the work wherever two things must never line up: the empty arc, the sequence of
primes and of hue centres, the hue step from floor to floor, the swells (7, 18 and 47 waves round the
chain, Lucas numbers a golden ratio squared apart) and their periods. Each part's digit comes from a hash
of an unbounded cycle counter and the clock is wall time, so no evening repeats.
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

NAME = "The Last Carry"
DESCRIPTION = (
    "The whole site counts like a machine. A region lights in turn, inside it a strand, on every strand a "
    "pearl that hops, each hop finer and quicker than the last. When the pearls can shrink no more they turn "
    "white-hot, stop hopping and run along every wire as one smooth current. From the proof of the Hilbert-Smith "
    "conjecture. It never repeats."
)
DEFAULTS = {
    "speed": 1.0,
    "heat": 1.0,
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

_LATTICE = 6.0  # LEDs in the smallest pearl: the lattice, fixed before the prime is drawn
_SLOT_S = 185.0  # one count and one flow
_TICK_S = (2.4, 0.8)  # seconds per tick on the first floor and on the last
_HOP_S = (0.7, 0.62)  # seconds a hop takes at most, and the share of a tick it may take, so every tick keeps a rest
_LAG_S = 0.25  # a carry reaches each floor this long after it reached the floor below
_SNAP = (40.0, 0.15)  # cuts snap to a strand end while a part has this many LEDs, within this share of it
_RES = 64  # table steps per child
_PEARL = (260.0, 60.0)  # a lit child of this many LEDs starts to show as a pearl, and of this many is one
_HOLD = (0.7, 0.75, 2.4)  # the venue light to hold (mean of red + green + blue, each from 0 to 1), and the least and most gain that may hold it
_DRIVE = (0.1, 0.36, 0.46, 0.55)  # drive of the dark ground, of the lit great part, of the lit child of each great part, and of a swell's crest in the flow
_RIPPLE = (2.0, 0.2, 0.45, 0.06)  # a carry's ripple: seconds to cross its part, half width in children per child of the part, how far it turns a part toward a pearl, and the most of the venue that all ripples together may cover
_PITCH = 10.0 * _LATTICE  # LEDs from one pearl of the current to the next: the lattice shows at one pitch for every prime
_GLIDE = 10.0  # LEDs per second the current runs
_BEAD = (1.5, 10.0)  # LEDs from the centre of a pearl of the current to the end of its core, and to its edge
_HUE_LIT = 40.0  # degrees toward rose that the place where every floor is lit is turned
_HUE_WIDE = (50.0, 150.0)  # degrees the hues of the great parts span: this much for each part, up to this much
_HUE_SWELL = (12.0, 42.0)  # degrees the swells move the hue while it counts, and more in the flow
_HUE_DRIFT = (5.0, 3.0)  # degrees the whole palette sways, on two periods a golden ratio apart
_SWELLS = ((7, 0.5, 34.0), (18, 0.3, 34.0 * _PHI), (47, 0.2, 34.0 * _PHI * _PHI))  # waves round the chain, weight, period

_HOT_RIM = np.array([1.0, 0.08, 0.25], dtype=np.float32)  # the current: rose at full drive
_HOT_CORE = np.array([1.0, 0.45, 0.58], dtype=np.float32)  # and rose-white at its core

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _oklab_hue(rgb: np.ndarray) -> np.ndarray:
    lab = np.cbrt(np.asarray(rgb, dtype=np.float64) @ _RGB_LMS.T) @ _LMS_LAB.T
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0


def _wheel(lightness: float, power: float) -> np.ndarray:
    """Colours at half-degree steps of OKLab hue over two turns, as linear RGB, each the most saturated the LEDs can make.

    Hues lighter than `lightness` are driven lower, so cyan and green do not outshine blue and violet. Hues
    that light two LED colours are held to a total drive of `power`.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    # OKLab lightness is the cube root of light.
    rgb = rgb * np.minimum(np.minimum(1.0, (lightness / lab[:, 0]) ** 3), power / rgb.sum(axis=1))[:, None]
    grid = np.arange(1440) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1).astype(np.float32)


_BRIGHT = _wheel(0.86, 2.2)  # every colour of the piece, scaled by its drive
_FULL = _BRIGHT / _BRIGHT.max(axis=1, keepdims=True)  # the same hues at full drive, for the pearls
_ARC = 360.0 / _PHI  # the golden section of the wheel that the count may use
_ARC_LO = float(_oklab_hue(np.array([1.0, 0.56, 0.03]))) + 0.5 * (360.0 - _ARC)  # the golden angle centred on yellow stays empty

# Module-level caches. Studio clears ctx.state each time a controller drops or returns, and a cache
# rebuilt at that moment shows on the lights as a freeze.
_GEO: dict[str, Any] = {}
_TOWERS: dict[tuple, dict[str, Any]] = {}
_CYCLES: dict[tuple, dict[str, Any]] = {}
_TABLES: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _ss(a: float, b: float, x: float) -> float:
    u = min(1.0, max(0.0, (x - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


def _h64(tag: str, k: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big")


def _h01(tag: str, k: int) -> float:
    """Hash of a cycle counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return _h64(tag, k) / 2.0**64


def _golden(k: int, offset: float = 0.0) -> float:
    """The k-th point of the golden-ratio rotation of [0, 1): consecutive points never fall close together."""
    return math.fmod(k / _PHI + offset, 1.0)


def _turn(tt: float, period_s: float) -> float:
    """Phase in radians of a slow cycle, reduced in float64 so months of uptime lose no precision."""
    return _TWO_PI * math.fmod(tt / period_s, 1.0)


def _mix(a: np.ndarray, seed: int) -> np.ndarray:
    """A 64-bit hash of each integer in `a` (splitmix64)."""
    z = a.astype(np.uint64) + np.uint64(seed)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


# ── The venue: one closed chain, and the tower of its parts ─────────────────────────────────────


def _geometry(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    ids, idx = getattr(ctx, "controller_ids", None), getattr(ctx, "led_indices", None)
    geo = _GEO.get("geo")
    # The engine passes the same arrays for every frame of a scene, so hashing them every frame is waste.
    if geo is not None and geo["ref"][0] is xyz and geo["ref"][1] is ids and geo["ref"][2] is idx:
        return geo
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    n = len(pts)
    wired = ids is not None and idx is not None and len(ids) == n and len(idx) == n
    wires = "|".join(map(str, ids)).encode() + np.asarray(idx, dtype=np.int64).tobytes() if wired else b""
    key = hashlib.blake2b(pts.tobytes() + wires, digest_size=8).digest()
    if geo is None or geo["key"] != key:
        tree = cKDTree(pts)
        near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
        pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
        counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
        excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
        if wired:
            # Fixtures in a loop round the site, and inside a fixture the order of the wire.
            ctrl = np.unique(np.asarray(ids), return_inverse=True)[1]
            mid = np.median(pts, axis=0)
            cent = np.array([pts[ctrl == c].mean(axis=0) for c in range(int(ctrl.max()) + 1)])
            rank = np.argsort(np.argsort(np.arctan2(cent[:, 2] - mid[2], cent[:, 0] - mid[0])))
            wire = np.asarray(idx, dtype=np.int64)
            order = np.lexsort((wire, rank[ctrl]))
        else:
            ctrl, wire, order = np.zeros(n, dtype=np.int64), np.arange(n), np.arange(n)
        # Places where a cut may snap: the end of a fixture (3), the end of a strand (2), a sharp turn of the wire (1).
        line = pts[order]
        length = np.linalg.norm(np.diff(line, axis=0), axis=1) / pitch
        score = np.where(np.diff(ctrl[order]) != 0, 3.0, np.where((np.diff(wire[order]) > 4) | (length > 10.0), 2.0, 0.0))
        k = np.arange(max(0, n - 1))
        back, ahead = line[k] - line[np.maximum(k - 4, 0)], line[np.minimum(k + 5, n - 1)] - line[np.minimum(k + 1, n - 1)]
        turn = (back * ahead).sum(axis=1) / np.maximum(np.linalg.norm(back, axis=1) * np.linalg.norm(ahead, axis=1), 1e-9)
        score = np.maximum(score, (turn < -0.3) * 1.0)
        pos = np.empty(n, dtype=np.int64)
        pos[order] = np.arange(n)
        u = (pos + 0.5) / n
        geo = _GEO["geo"] = {
            "key": key,
            "n": n,
            "pos": pos,
            "breaks": np.flatnonzero(score > 0.0) + 1,
            "scores": score[score > 0.0],
            "at": (pos + 0.5).astype(np.float32),
            # The swells: whole numbers of waves round the closed chain, as cosine and sine of each LED's place.
            "waves": np.concatenate([[np.cos(_TWO_PI * w * u), np.sin(_TWO_PI * w * u)] for w, _, _ in _SWELLS]).astype(np.float32),
            "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0))[:, None],
        }
        geo["share"] = geo["gain255"][:, 0] / geo["gain255"].sum()  # each LED's share of the venue's light
    geo["ref"] = (xyz, ids, idx)
    return geo


def _tower(geo: dict[str, Any], p: int) -> dict[str, Any]:
    """The chain cut into p parts, each into p again, down to the last floor whose parts hold a lattice pearl."""
    key = (geo["key"], p)
    hit = _TOWERS.get(key)
    if hit is not None:
        return hit
    if len(_TOWERS) > 6:
        _TOWERS.clear()
    n, breaks, scores = geo["n"], geo["breaks"], geo["scores"]
    floors = max(1, int(math.log(max(n, 1) / _LATTICE) / math.log(p) + 1e-9))
    at = geo["pos"] + 0.5
    bounds = np.array([0.0, float(n)])
    coord, parent = [], []
    for j in range(1, floors + 1):
        a, b = bounds[:-1], bounds[1:]
        cuts = (a[:, None] + (b - a)[:, None] * np.arange(1, p) / p).ravel()
        if n / p**j >= _SNAP[0] and len(breaks):
            tol = np.repeat((b - a) / p, p - 1) * _SNAP[1]
            lo, hi = np.searchsorted(breaks, cuts - tol), np.searchsorted(breaks, cuts + tol, side="right")
            for i in np.flatnonzero(hi > lo):
                cand = breaks[lo[i] : hi[i]]
                cuts[i] = cand[np.argmax(scores[lo[i] : hi[i]] * 1e6 - np.abs(cand - cuts[i]))]
        bounds = np.sort(np.concatenate([bounds, cuts]))
        q = np.clip(np.searchsorted(bounds, at, side="right") - 1, 0, p**j - 1)
        coord.append(((q % p) + (at - bounds[q]) / np.maximum(bounds[q + 1] - bounds[q], 1e-6)).astype(np.float32))
        parent.append(q // p)
    hit = _TOWERS[key] = {"floors": floors, "coord": coord, "parent": parent}
    return hit


def _table(p: int, soft: float) -> tuple[np.ndarray, np.ndarray]:
    """Lift along one part for each child the light may sit on, and the pearl inside that lift.

    Row k, column c: the light sits on child k, and c runs from 0 to p along the part.
    """
    key = (p, soft)
    if key not in _TABLES:
        x = (np.arange(p * _RES, dtype=np.float32) + 0.5) / _RES - np.arange(p, dtype=np.float32)[:, None]
        up, down = np.clip((x + soft) / (2.0 * soft), 0.0, 1.0), np.clip((x - 1.0 + soft) / (2.0 * soft), 0.0, 1.0)
        lit = (up * up * (3.0 - 2.0 * up) * (1.0 - down * down * (3.0 - 2.0 * down))).ravel()
        # The pearl is the bright middle of the lit child. With p = 2 half of every part is lit, so it is narrower still.
        _TABLES[key] = (lit, lit ** (8 if p == 2 else 4))
    return _TABLES[key]


def _palette(k: int) -> tuple[int, float]:
    """Prime of cycle k, and where along the arc its hues sit, from 0 to 1."""
    # Steps of the golden rotation never land in the same third twice running, so the prime always changes.
    return (2, 3, 5)[int(_golden(k) * 3.0)], _golden(k, 0.5)


def _cycle(geo: dict[str, Any], k: int) -> dict[str, Any]:
    """Everything that cycle k fixes: its prime, its timetable, where each part starts to count, and its hues."""
    key = (geo["key"], k)
    hit = _CYCLES.get(key)
    if hit is not None:
        return hit
    if len(_CYCLES) > 3:
        _CYCLES.clear()
    p, along = _palette(k)
    tower = _tower(geo, p)
    floors, n = tower["floors"], geo["n"]
    # Timetable. Ticks quicken by a fixed ratio from floor to floor, and later floors last longer.
    ratio = (_TICK_S[1] / _TICK_S[0]) ** (1.0 / max(1, floors - 1))
    tick = [_TICK_S[0] * ratio**f for f in range(floors)]
    share = [0.6 + 0.8 * f / max(1, floors - 1) for f in range(floors)]
    count_s = 104.0 + 8.0 * _h01("count", k)
    ticks = [max(3, round(count_s * s / sum(share) / tk)) for s, tk in zip(share, tick)]
    start, counts = [0.0], [0.0]
    for f in range(floors):
        start.append(start[-1] + ticks[f] * tick[f])
        counts.append((counts[-1] + ticks[f]) * p)
    size = [n / p ** (j + 1) for j in range(floors)]
    # Hue is a place's address in the tower, a p-adic number, written in its first two digits only so that
    # colour lives in large regions. The first digit spreads the great parts over a wide window (a pair, a
    # triad or a pentad). The second takes a step smaller by p and by the golden ratio.
    widths = [min(_HUE_WIDE[1], _HUE_WIDE[0] * p) / (p * _PHI) ** j if j < 2 else 0.0 for j in range(floors)]
    room = 0.5 * (_ARC - _HUE_LIT) - _HUE_SWELL[0] - sum(_HUE_DRIFT)  # the hues of all floors must stay inside the arc
    reach = sum(0.5 * w * (p - 1.0) / p for w in widths)
    if reach > room:
        widths, reach = [w * room / reach for w in widths], room
    margin = reach + _HUE_SWELL[0] + sum(_HUE_DRIFT)
    # Each great part is its own coset: one adding machine started at its own number, so its carries climb
    # as one machine's do and the great parts carry at different moments. The top floor is one machine for
    # the whole site, and it runs on the number of the first great part.
    number = [_h64(f"coset{g}", k) % p**floors for g in range(p)]
    great = np.minimum(tower["coord"][0].astype(np.int64), p - 1)
    shift = [np.array([number[0 if j == 0 else g] for g in range(p)], dtype=np.float64) / p ** (floors - 1 - j) for j in range(floors)]
    # Each part runs its own way along the wire.
    cq, way, hue = [], [], np.zeros(n, dtype=np.float32)
    for j in range(floors):
        h = _mix(tower["parent"][j], _h64(f"part{j}", k))
        flip, rot = (h >> np.uint64(20)) & np.uint64(1), ((h >> np.uint64(32)) % np.uint64(p)).astype(np.int64)
        c = tower["coord"][j]
        cf = np.where(flip == 1, p - c, c)
        cq.append(np.minimum((cf * _RES).astype(np.int64), p * _RES - 1))
        way.append(cf.astype(np.float32))
        digit = (np.minimum(c.astype(np.int64), p - 1) + rot) % p
        hue += (widths[j] * ((digit + 0.5) / p - 0.5)).astype(np.float32)
    # Cuts snap to fixture ends, so parts differ in size. Each region is driven by its share of the venue, so a
    # hop puts the same light on the site whichever part it lands on.
    norm = []
    for j in range(min(2, floors)):
        part = great if j == 0 else great * p + np.minimum(tower["coord"][1].astype(np.int64), p - 1)
        have = np.bincount(part, weights=geo["share"], minlength=p ** (j + 1))
        norm.append(np.clip(p ** -(j + 1) / np.maximum(have, 1e-9), 0.6, 1.6).astype(np.float32).take(part))
    hit = _CYCLES[key] = {
        "p": p,
        "norm": norm,
        "centre": _ARC_LO + margin + along * (_ARC - _HUE_LIT - 2.0 * margin),
        "floors": floors,
        "tick": tick,
        "start": start,
        "counts": counts,
        "release": start[-1],
        "great": great,
        "shift": shift,
        "cq": cq,
        "way": way,
        "hue": hue,
        "hop": [min(_HOP_S[0], _HOP_S[1] * tk) for tk in tick],
        "lag": [_LAG_S * (floors - 1 - j) for j in range(floors)],
        # The two coarse floors are whole fixtures and strand groups with hard edges a few LEDs wide. The
        # finer floors are pearls.
        "table": [_table(p, 0.5 if s <= _PEARL[0] else max(1.5 / _RES, 4.0 / s)) for s in size],
        "drive": [_DRIVE[1 + j] * math.sqrt(p / 3.0) if j < 2 else 0.0 for j in range(floors)],  # equal light for every prime
        "pearl": [_ss(_PEARL[0], _PEARL[1], s) for s in size],
    }
    return hit


def _when(cyc: dict[str, Any], j: int, fj: int, count: np.ndarray) -> np.ndarray:
    """Seconds into the slot at which floor j, read while floor fj ticks, reaches `count` (its machine's number taken off).

    Ticks change length when a new floor starts, so a moment just before or after `then` may lie in the floor
    before or after fj. Seconds counted at one tick length across that change would jump.
    """
    p, start, counts, tick = cyc["p"], cyc["start"], cyc["counts"], cyc["tick"]
    out = None
    for g in range(max(j, fj - 1), min(cyc["floors"], fj + 2)):
        at = start[g] + (count * p ** (g - j) - counts[g]) * tick[g]
        out = at if out is None else np.where(count * p ** (g - j) >= counts[g], at, out)
    return out


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render The Last Carry onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    heat_amt = float(np.clip(params.get("heat", DEFAULTS["heat"]), 0.0, 1.0))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))

    geo = _geometry(xyz, ctx)
    k = math.floor(tt / _SLOT_S)
    tau = tt - k * _SLOT_S
    cyc = _cycle(geo, k)
    p, floors = cyc["p"], cyc["floors"]
    after = tau - cyc["release"]  # seconds since the machine stopped
    flow = max(1.0 - _ss(0.0, 6.0, tau), _ss(1.0, 6.0, after))  # 0 while it counts, 1 while it flows

    # ── The swells: long waves that travel round the chain, always there, and the whole picture in the flow ──
    kick, lift, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, tide, glint = params.get("_music_tail", (0.0, 0.0, 0.0))
    coef, coef2 = [], []
    # A broad wave leads each phrase. Its fine ripples follow, with a glint at the crest.
    for i, (_, weight, period) in enumerate(_SWELLS):
        fine = i / (len(_SWELLS) - 1)
        th, th2 = _turn(tt, period), _turn(tt, period / _PHI)  # the lift rides the same waves at its own speeds
        th += 0.36 * (kick + fine * (echo - kick)) + 0.90 * lift + 0.44 * fine * treble
        th2 += 0.20 * echo + 0.60 * tide + 0.32 * fine * glint
        coef += [weight * math.cos(th), weight * math.sin(th)]
        coef2 += [weight * math.cos(th2), weight * math.sin(th2)]
    swell = np.asarray(coef, dtype=np.float32) @ geo["waves"]
    centre = cyc["centre"]
    if tau > _SLOT_S - 30.0:  # the palette turns to the next cycle's under the flow
        centre += (_cycle(geo, k + 1)["centre"] - centre) * _ss(_SLOT_S - 30.0, _SLOT_S - 2.0, tau)
    centre += _HUE_DRIFT[0] * math.sin(_turn(tt, 89.0)) + _HUE_DRIFT[1] * math.sin(_turn(tt, 89.0 * _PHI))
    hue = swell * np.float32(_HUE_SWELL[0] + _HUE_SWELL[1] * flow) + np.float32(centre)

    # ── The machine: on every floor the light sits on one child of every part, and hops on the tick ──
    level = np.full(n, _DRIVE[0], dtype=np.float32)  # the dark ground: every strand keeps a low glow
    turn = np.zeros(n, dtype=np.float32)  # how far a place is turned toward rose
    pearl = np.zeros(n, dtype=np.float32)
    ripple = np.zeros(n, dtype=np.float32)
    if flow < 0.999:
        start, counts, tick = cyc["start"], cyc["counts"], cyc["tick"]
        f = min(floors, int(np.searchsorted(start, tau, side="right"))) - 1  # the floor now counting, from 0
        fresh = _ss(0.0, 1.5, tau - start[f]) if f else 1.0  # the newest floor fades in
        on = 1.0 - flow

        great, row = cyc["great"], np.float64(p * _RES)
        alone = 1.5 * (1.0 if f == 0 else 1.0 - fresh if f == 1 else 0.0)  # the great part shines brighter until the floor below it shows
        for j in range(f + 1):
            # Each floor reads the count a little later than the floor below it, so a carry is seen to climb.
            then = min(tau - cyc["lag"][j], cyc["release"])
            then = max(then, start[j])  # at rest where its own clock will start, so the first tick goes on from there
            fj = min(floors, int(np.searchsorted(start, then, side="right"))) - 1
            x = (counts[fj] + (then - start[fj]) / tick[fj]) / p ** (fj - j) + cyc["shift"][j]
            m = np.floor(x) + 1.0  # the tick on which this floor's hop ends, for each great part
            u = np.clip(1.0 - (_when(cyc, j, fj, m - cyc["shift"][j]) - then) / cyc["hop"][j], 0.0, 1.0)
            frac = (0.5 * u + 0.5 * u * u * (3.0 - 2.0 * u)).astype(np.float32).take(great)  # a hop starts and stops with a small snap, as a tick does
            # A hop has no place between two children: the light leaves one child as it arrives on the next.
            here = (np.mod(m - 1.0, p) * row).astype(np.int64).take(great) + cyc["cq"][j]
            there = (np.mod(m, p) * row).astype(np.int64).take(great) + cyc["cq"][j]
            glow, bead = cyc["table"][j]
            # The lit great part, and the lit child of every great part, are the bright regions of the site.
            w = on * (fresh if j == f else 1.0)
            if cyc["drive"][j] > 0.0:
                lit = glow.take(here)
                lit += (glow.take(there) - lit) * frac
                level += lit * cyc["norm"][j] * np.float32(cyc["drive"][j] * w * (1.0 + alone if j == 0 else 1.0))
                turn += lit * np.float32(0.5 * w)
            # The lit child of the last floors is a pearl, once it is short enough to sit on a wire.
            a = on * cyc["pearl"][j] * (fresh if j == f else 1.0 - fresh if j == f - 1 else 0.0) * (1.0 - _ss(0.3, 2.0, after))
            if a > 0.0:
                lit = bead.take(here)
                lit += (bead.take(there) - lit) * frac
                pearl += lit * np.float32(a)
            # The carry. When the light of a floor comes back to the first child of its part, a ripple runs from
            # there over the whole part, and lands where the floor above hops. Ripples of the floors above start
            # a lag later on parts p times longer, so a carry climbs from wire to strand to fixture.
            if j:
                back = np.floor(x / p) * p - cyc["shift"][j]
                for b in (back, back - p):  # the latest return, and the one before it, whose ripple may still run
                    s = then - _when(cyc, j, fj, b)  # seconds since this floor's light came back to the first child
                    s[then - s < start[j]] = _RIPPLE[0]  # a return before this floor's clock started sends no ripple
                    if float(s.min()) < _RIPPLE[0]:
                        half = _RIPPLE[1] * p  # the ripple covers the same share of its part for every prime
                        front = (s / _RIPPLE[0] * (p + 2.0 * half) - half).astype(np.float32).take(great)
                        d = np.minimum(np.abs(cyc["way"][j] - front) * np.float32(1.0 / half), np.float32(1.0))
                        d = np.float32(1.0) - d * d
                        ripple = np.maximum(ripple, d * d * np.float32(on * (fresh if j == f else 1.0)))
        # Ripples share a fixed light budget, so many carries at once never lift the venue in unison.
        cover = float(ripple @ geo["share"])
        pearl = np.maximum(pearl, ripple * np.float32(_RIPPLE[2] * min(1.0, _RIPPLE[3] / max(cover, 1e-6)) * (1.0 - _ss(0.3, 2.0, after))))

    # The flow keeps half of its count's hues under the current, and lets them go before the next count.
    hue += cyc["hue"] * np.float32(_ss(0.0, 6.0, tau) * (1.0 - 0.5 * _ss(1.0, 6.0, after)) * (1.0 - _ss(_SLOT_S - 30.0, _SLOT_S - 2.0, tau)))

    # ── The unlock: the pearls stop and turn hot, and the lattice shows on every wire and starts to run ──
    heat = 0.0
    if after > 0.3:
        _, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
        grow = (0.35 + 0.65 * _ss(0.3, 2.6, after)) * (1.0 + 0.08 * mid)
        heat = heat_amt * _ss(0.3, 1.8, after) * (1.0 - _ss(_SLOT_S - 7.0, _SLOT_S - 4.5, tau))
        # The current keeps the beat of the last tick. Its hops are short, the rests between them close, and
        # the hops join into one glide.
        run = max(0.0, after - 2.4)
        beat = cyc["tick"][-1]
        shift = _GLIDE * (run - 0.6 * (1.0 - _ss(4.0, 16.0, run)) * beat / _TWO_PI * math.sin(_TWO_PI * run / beat))
        shift += _LATTICE * (0.10 * kick + 0.24 * lift + 0.06 * treble)
        pitch = n / max(1, round(n / _PITCH))  # a whole number of pearls round the closed chain
        d = np.abs(np.mod(geo["at"] - np.float32(math.fmod(shift, pitch)), np.float32(pitch)) - np.float32(0.5 * pitch))
        # A pearl is longer on the crest of a swell, so the current itself rises and falls in long waves.
        reach = (np.asarray(coef2, dtype=np.float32) @ geo["waves"]) * np.float32(0.2 * (_BEAD[1] - _BEAD[0]) * grow) + np.float32((_BEAD[1] - _BEAD[0]) * grow)
        bead = np.clip((d - np.float32(_BEAD[0] * grow)) / reach, 0.0, 1.0)
        a = _ss(0.3, 1.6, after) * (1.0 - _ss(_SLOT_S - 4.5, _SLOT_S - 1.0, tau))
        pearl = np.maximum(pearl, (1.0 - bead * bead * (3.0 - 2.0 * bead)) * np.float32(a))
    swells = max(flow, 1.0 - _ss(6.0, 26.0, tau))  # the swells outlast the flow while a new count lights its first regions
    if swells > 0.0:
        # In the flow the regions melt into long swells that travel round the chain, with dark between them.
        crest = np.clip((np.asarray(coef2, dtype=np.float32) @ geo["waves"] + np.float32(0.15)) * np.float32(1.6), 0.0, 1.0)
        crest = crest * crest * (np.float32(3.0) - np.float32(2.0) * crest)
        level += crest * np.float32(_DRIVE[3] * swells)
        turn += crest * np.float32(0.5 * swells)

    # ── Colour: hue is the part's address in the tower, and "lit" is turned toward rose ──
    hue += turn * np.float32(_HUE_LIT)
    hi = (hue * np.float32(2.0)).astype(np.intp)
    rgb = _BRIGHT.take(hi, axis=0) * level[:, None]
    # A pearl is its own hue at full drive with a white core while it hops. Once it is the lattice it is rose
    # with a white-hot core.
    core = (pearl**4 * np.float32(0.35))[:, None]
    tint = _FULL.take(hi, axis=0)
    tint = (tint + (np.float32(1.0) - tint) * core) * np.float32(1.0 - heat)
    if heat > 0.0:
        tint += (_HOT_RIM + (_HOT_CORE - _HOT_RIM) * (pearl**4)[:, None]) * np.float32(heat)
    rgb += (tint - rgb) * pearl[:, None]
    # The venue holds one light level: when a hop lands on a larger part, or few regions are lit at the turn of a
    # cycle, the whole picture is lowered or raised a little, so the site never brightens or dims in unison.
    gain = min(_HOLD[2], max(_HOLD[1], _HOLD[0] / max(float(rgb.sum(axis=1) @ geo["share"]), 1e-4)))
    clipped = float(np.minimum(rgb * np.float32(gain), np.float32(1.0)).sum(axis=1) @ geo["share"])  # bright regions cannot go past full drive
    gain = min(_HOLD[2], max(_HOLD[1], gain * min(1.3, max(1.0, _HOLD[0] / max(clipped, 1e-4)))))
    rgb *= np.float32(gain)

    # ── Dense-cluster damping and a clean dark floor ───────────────────────────────────────────
    out = np.minimum(rgb * geo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
