"""Erdős Constellations: whole strands of light stand in evenly spaced rows, like fence posts, however thin the set.

Source: github.com/openai/math, family 159, "Quasipolynomial Bounds for Arithmetic Progressions"
(2026-09-23, machine-written and not yet checked by others, read as raw research data). It claims a proof
of Erdős's conjecture: a set of positive integers whose reciprocals sum to infinity contains arithmetic
progressions a, a+d, ..., a+(k-1)d of every length k. The engine is a bound r_k(N) <= C N exp(-c (log N)^eps)
on the size of a set in {1..N} with no k-term progression.

What it unlocks. Before, long even runs were promised only in sets that fill a fixed share of the integers
(Szemerédi), or in special sets such as the primes (Green and Tao). If the paper holds, size alone is enough:
however thin and shapeless a set is, order cannot be kept out of it, and nothing need be known about the set.
The unlock stays inside mathematics. The mode shows it on the one big shapeless set at hand: this venue.

What each part of the picture is:

  * Posts. At load the mode cuts every wire where it turns from going down to going up, so each hanging leg
    of a strand becomes one post, and two legs that hang side by side are one post. Each post is a whole
    column of light with one place on the ground. Everything else (the tree, the stairs, the tent and the
    outlines) is cut into pieces of a few dozen LEDs along its wire. Posts and pieces are the units: every
    unit always changes as one.
  * The set. At any moment some units are members. A member glows crimson to scarlet at about 80% drive,
    the rest glow violet at about 26%, so the set reads as a scatter of lit strands on a low ground. Each unit
    draws its membership again every 55 s at its own moment, so a few strands change every second. The
    share of members breathes between about 70% and 25% of the units.
  * A row. Every few seconds the mode looks along one direction on the ground and finds, among the
    member posts only, the longest run whose places stand at equal steps along it (within 2.5 cm, steps
    0.12 to 0.35 units, inside a strip half a unit wide). The posts of that run light ice cyan one after
    another at an even pace, as fence posts do, stand for three seconds and fade. This is the progression
    a, a+d, a+2d, ... with the venue's own posts as the numbers. Nothing is planted: the run exists in the
    map or it does not. A longer run is rarer and is drawn whiter.
  * The unlock. When the set is full, runs of four to six posts are common. When it thins, the runs get
    shorter, but they keep coming. The old theorems spoke for the full crowd, the new one for the thin one.
  * The great alignment. About every twenty seconds the longest run of all posts along a new direction
    rings slowly, and then every slice of the venue at the same step answers, slice after slice outward from
    it at one pace, posts and fixtures alike. A shifted progression is a progression: the proof leans on that
    at every step, and here every shift of the row answers.
  * Density. The hue of each unit leans toward magenta as its real neighbourhood gets more crowded, counted
    in balls of three sizes that take turns. Density on a region is the quantity the proof tracks and raises
    step by step.

Colour, in OKLab and linear light. The set is warm and close: crimson to scarlet for members on a violet ground,
each more magenta where its place is crowded, drifting by hue rotation only. Found order is cold and far: ice
cyan, the complement of crimson, at full drive, so a row shows at the greatest contrast the LEDs can make. A
longer row is whiter by an even step for each post more. Cyan half laid over crimson is grey, so a post comes
and goes through blue-violet, which mixes with either side without greying. The ground stays at about a quarter
drive so the rig never shows black, and the rows are the brightest thing on the site. No gold: in this set of
modes gold belongs to four other proofs.

The golden ratio: the row slot is 2 phi seconds and the mean time between great alignments 13 phi seconds.
The three ball sizes stand in ratio phi. Membership epochs and slow periods are Fibonacci numbers of seconds.
Great alignments take directions a golden angle apart, so they visit every side of the venue.

Nothing loops and no viewpoint is used. Rows and memberships are drawn by hashing unbounded epoch numbers of the
clock, which is wall time (`LEDMAP_T0` pins it). Output is linear light.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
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

NAME = "Erdős Constellations"
DESCRIPTION = (
    "A crimson set of lit strands on a violet ground. Every few seconds strands that stand at equal steps along one "
    "line light ice cyan one after another, like fence posts. Thin the set and the rows keep coming, as Erdős "
    "conjectured. About every twenty seconds every slice at the same step answers, marching across the venue."
)
DEFAULTS = {
    "speed": 1.0,
    "alignments": 0.8,
    "thinning": 0.6,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_GOLDEN_ANGLE = 2.0 * math.pi * (1.0 - 1.0 / _PHI)
# The venue's posts live here, not in ctx.state: Studio clears ctx.state each time a controller drops or returns.
_LIVE: dict[str, Any] = {}

_TURN = 3.0  # a wire turns when it has gone this many LED pitches back the other way
_PIECE = 48  # longest unit along a wire, in LEDs
_LEGS = 0.035  # legs that hang closer than this on the ground are one post
_STEP_MIN, _STEP_MAX = 0.12, 0.35  # step of a row on the ground, in units
_TOL, _BAND = 0.025, 0.25  # how far a post may stand from its exact place along the row, and across it
_KMAX = 9  # longest row looked for
_MEMBER, _GROUND = 0.8, 0.26  # drive of a member and of the rest
_EPOCH_S, _CHANGE_S = 55.0, 1.5  # how often a unit draws its membership again, and how long the change takes
_FULL, _THIN = 0.7, 0.25  # share of members when the set is full, and at its thinnest
_BALL = 5.0  # smallest ball in which crowding is counted, in LED pitches
_SLOT_S = 2.0 * _PHI  # one row may start in each slot
_HOP_S, _RISE_S, _FADE_S = 0.45, 1.3, 1.6  # seconds between posts of a row, and to light and to fade one post
_HOLD_S = 3.0  # how long a row stands once its last post is lit
_EVENT_S = 13.0 * _PHI  # mean time between great alignments, about 21 s
_SLICE = 0.022  # half the width of a slice that answers in a great alignment, in units
_ICE_WHITE = np.array([0.8, 0.94, 1.0], dtype=np.float32)

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float, floor: float = 0.0) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB, each the most saturated the LEDs can make.

    Hues lighter than `lightness` are driven lower, so cyan does not outshine the rest. Hues darker
    than `floor` take just enough white to reach it, so blue and violet do not read as gaps.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    tint = np.linspace(0.0, 0.6, 121)[:, None, None]
    tinted = rgb + tint * (1.0 - rgb)
    light = (np.cbrt(tinted @ _RGB_LMS.T) @ _LMS_LAB.T)[..., 0]
    rgb = tinted[np.argmax(light >= floor, axis=0), np.arange(len(t))]
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_EVEN = _wheel(0.78, 0.52)  # the set's wheel: every hue equally light
_ICE = _wheel(0.86, 0.68)  # the rows' wheel: lighter, for colour at full drive


def _at_hue(deg: Any, wheel: np.ndarray) -> np.ndarray:
    """Colour of a hue angle (scalar or array), interpolated between table entries."""
    u = np.asarray(deg, dtype=np.float64) % 360.0 * 2.0
    i = np.floor(u).astype(np.intp)
    f = (u - i)[..., None]
    return wheel[i % 720] * (1.0 - f) + wheel[(i + 1) % 720] * f


# Colour of a row by its length (3, 4, ... 7 and more): ice cyan, whiter by an even step for each post more.
_ROW_RGB = (_at_hue(205.0, _ICE) + np.linspace(0.0, 0.72, 5)[:, None] * (_ICE_WHITE - _at_hue(205.0, _ICE))).astype(np.float32)
_VIA = _at_hue(285.0, _EVEN).astype(np.float32)  # blue-violet: a post comes and goes through it
_RAMP = np.linspace(0.0, 1.0, 256)


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _h01(tag: str, k: int) -> float:
    """Hash of an epoch counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _hash01(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vector hash of two integer arrays to [0, 1) (splitmix64)."""
    with np.errstate(over="ignore"):
        x = a.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + b.astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / 2.0**53


def _wave(tt: float, period_s: float, offset: float = 0.0) -> float:
    """sin of a slow cycle, with the phase reduced in float64 so years of uptime lose no precision."""
    return math.sin(2.0 * math.pi * math.fmod(tt / period_s + offset, 1.0))


def _segment(pts: np.ndarray, wire: np.ndarray, pitch: float) -> np.ndarray:
    """Cut each wire into legs where it turns between going down and going up, and pieces of at most _PIECE LEDs."""
    unit = np.zeros(len(pts), dtype=np.intp)
    u = 0
    bounds = np.flatnonzero(np.diff(np.concatenate([[-1], wire, [-2]])))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        y = pts[lo:hi, 1]
        ys = np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
        run0, direction, ext, at = 0, 0, ys[0], 0
        for j in range(hi - lo):
            if j - run0 >= _PIECE:
                u, run0, direction, ext, at = u + 1, j, 0, ys[j], j
            if direction == 0:
                if abs(ys[j] - ext) > _TURN * pitch:
                    direction, ext, at = (1 if ys[j] > ext else -1), ys[j], j
            elif direction * (ys[j] - ext) > 0:
                ext, at = ys[j], j
            elif abs(ys[j] - ext) > _TURN * pitch:
                # Turned: the new leg starts just after the highest or lowest point, not where the turn was seen.
                u, run0, direction, ext, at = u + 1, at + 1, -direction, ys[j], j
                unit[lo + run0 : lo + j] = u
            unit[lo + j] = u
        u += 1
    return unit


def _build_topology(xyz: np.ndarray, ctx: Any, key: tuple) -> dict[str, Any]:
    n = len(xyz)
    raw = np.asarray(xyz, dtype=np.float64)
    # Everything below is in wire order: LEDs sorted by controller and by place along its wire.
    ids, led_index = getattr(ctx, "controller_ids", None), getattr(ctx, "led_indices", None)
    if ids is not None and led_index is not None and len(ids) == n and len(led_index) == n:
        ctrl = np.unique(np.asarray(ids), return_inverse=True)[1]
        index = np.asarray(led_index, dtype=np.int64)
    else:
        ctrl, index = np.zeros(n, dtype=np.intp), np.arange(n, dtype=np.int64)
    order = np.lexsort((index, ctrl))
    pts, ctrl, index = raw[order], ctrl[order], index[order]
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0

    # A wire ends where the controller changes, where LEDs are missing from the map, or where the next LED is far.
    joined = (ctrl[1:] == ctrl[:-1]) & (np.diff(index) <= 2) & (np.linalg.norm(np.diff(pts, axis=0), axis=1) < 4.0 * pitch)
    wire = np.concatenate([[0], np.cumsum(~joined)]).astype(np.intp)
    piece = _segment(pts, wire, pitch)

    # A leg is a post when it hangs: tall, narrow and long enough. Legs side by side on the ground are one post.
    count = np.bincount(piece)
    plan = pts[:, [0, 2]]
    centre = np.stack([np.bincount(piece, weights=plan[:, c]) / np.maximum(count, 1) for c in range(2)], axis=1)
    lo = np.full((len(count), 3), np.inf)
    hi = np.full((len(count), 3), -np.inf)
    np.minimum.at(lo, piece, pts)
    np.maximum.at(hi, piece, pts)
    ext = np.where(count[:, None] > 0, hi - lo, 0.0)
    leg = (count >= 6) & (ext[:, 1] >= 0.12) & (ext[:, 1] >= 1.5 * np.maximum(ext[:, 0], ext[:, 2]))
    legs = np.flatnonzero(leg)
    pairs = cKDTree(centre[legs]).query_pairs(_LEGS, output_type="ndarray") if len(legs) else np.zeros((0, 2), np.intp)
    n_post, post_of_leg = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(legs), len(legs))), directed=False) if len(legs) else (0, np.zeros(0, np.intp))
    # Units: posts first, then every other piece on its own.
    unit_of_piece = np.empty(len(count), dtype=np.intp)
    unit_of_piece[legs] = post_of_leg
    rest = np.flatnonzero(~leg)
    unit_of_piece[rest] = n_post + np.arange(len(rest))
    unit = unit_of_piece[piece]
    units = n_post + len(rest)
    size = np.bincount(unit, minlength=units).astype(np.float64)
    where = np.stack([np.bincount(unit, weights=plan[:, c], minlength=units) / np.maximum(size, 1.0) for c in range(2)], axis=1)
    posts = np.arange(n_post)
    if n_post < 3:  # a small or odd venue: every unit may stand in a row
        posts = np.arange(units)

    # Crowding: how many LEDs stand within a ball, at three sizes in ratio phi, as a rank from 0 (alone) to 1,
    # averaged over each unit.
    crowd = []
    for ball in (_BALL, _BALL * _PHI, _BALL * _PHI**2):
        cnt = np.asarray(tree.query_ball_point(pts, ball * pitch, return_length=True), dtype=np.float64)
        rank = np.searchsorted(np.sort(cnt), cnt) / max(1, n - 1)
        crowd.append((np.bincount(unit, weights=rank, minlength=units) / np.maximum(size, 1.0)).astype(np.float32))
    cnt = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float64)
    excess = np.maximum(1.0, cnt / (2.5 * max(1.0, float(np.median(cnt)))))  # damp only real thickets

    seed = int.from_bytes(hashlib.blake2b(np.round(where, 4).tobytes(), digest_size=4).digest(), "big")
    return {
        "key": key,
        "ref": (None, None, None),
        "order": order,
        "unit": unit,
        "units": units,
        "where": where,
        "posts": posts,
        "crowd": crowd,
        "gain": np.clip(1.0 / excess, 0.5, 1.0).astype(np.float32)[:, None],
        # Each unit draws its membership at its own moment in the epoch, so changes are spread over time.
        "offset": _hash01(np.arange(units), np.full(units, seed)),
        "salt": seed,
        "slots": {},
        "events": {},
        "live": None,
    }


def _events(tt: float, alignments: float) -> list[tuple[int, float]]:
    """Great alignments near tt, as (number, start time)."""
    out = []
    j0 = math.floor(tt / _EVENT_S)
    for j in (j0 - 1, j0, j0 + 1):
        if alignments > 0.01 and _h01("great-on", j) < 0.25 + alignments:
            out.append((j, (j + 0.35 + 0.3 * _h01("great", j)) * _EVENT_S))
    return out


def _members(topo: dict[str, Any], tt: float, thinning: float) -> np.ndarray:
    """How far each unit is a member at tt, from 0 to 1."""
    off, units = topo["offset"], topo["units"]
    phase = tt / _EPOCH_S + off
    k = np.floor(phase)
    since = (phase - k) * _EPOCH_S  # seconds since this unit last drew
    begin = (k - off) * _EPOCH_S
    ids = np.arange(units)
    salt = np.full(units, topo["salt"])
    # The share each draw uses is the share at the moment of the draw.
    share_now = _share_at(begin, thinning)
    share_was = _share_at(begin - _EPOCH_S, thinning)
    now = (_hash01(ids * 7919 + salt, k.astype(np.int64)) < share_now).astype(np.float64)
    was = (_hash01(ids * 7919 + salt, k.astype(np.int64) - 1) < share_was).astype(np.float64)
    return was + (now - was) * _ss(0.0, _CHANGE_S, since)


def _share_at(times: np.ndarray, thinning: float) -> np.ndarray:
    """Share of the units that are members at each time. It breathes slowly between full and thin."""
    depth = (_FULL - _THIN) * thinning
    a = 2.0 * np.pi * np.mod(times / 89.0, 1.0)
    b = 2.0 * np.pi * np.mod(times / 144.0 + 0.3, 1.0)
    return _FULL - depth * 0.5 * (1.0 + 0.5 * (np.sin(a) + np.sin(b)))


def _longest_row(where: np.ndarray, ok: np.ndarray, angle: float, rng: np.random.Generator) -> np.ndarray:
    """The longest run of `ok` places at equal steps along direction `angle`, as indices in order. Empty if none of 3."""
    cand = np.flatnonzero(ok)
    if len(cand) < 3:
        return np.zeros(0, dtype=np.intp)
    d = np.array([math.cos(angle), math.sin(angle)])
    u, v = where[cand] @ d, where[cand] @ np.array([-d[1], d[0]])
    by_u = np.argsort(u, kind="stable")
    cand, u, v = cand[by_u], u[by_u], v[by_u]
    a, b = np.triu_indices(len(cand), 1)
    step = u[b] - u[a]
    keep = (step >= _STEP_MIN) & (step <= _STEP_MAX) & (np.abs(v[b] - v[a]) <= _BAND)
    a, b, step = a[keep], b[keep], step[keep]
    if len(a) == 0:
        return np.zeros(0, dtype=np.intp)
    rows = np.full((len(a), _KMAX), -1, dtype=np.intp)
    rows[:, 0], rows[:, 1] = a, b
    alive = np.ones(len(a), dtype=bool)
    for j in range(2, _KMAX):
        want = u[a] + j * step
        hit = np.clip(np.searchsorted(u, want), 1, len(u) - 1)
        hit = np.where(np.abs(u[hit - 1] - want) < np.abs(u[hit] - want), hit - 1, hit)
        alive &= (np.abs(u[hit] - want) <= _TOL) & (np.abs(v[hit] - v[a]) <= _BAND) & (hit != rows[:, j - 1])
        if not alive.any():
            break
        rows[alive, j] = hit[alive]
    k = (rows >= 0).sum(axis=1)
    best = np.flatnonzero(k == k.max())
    row = rows[best[int(rng.integers(len(best)))]]
    row = row[row >= 0]
    return cand[row] if len(row) >= 3 else np.zeros(0, dtype=np.intp)


def _group(units: np.ndarray, start: np.ndarray, life: np.ndarray, colour: np.ndarray, glow: np.ndarray) -> dict[str, Any]:
    return {"unit": units.astype(np.intp), "start": start.astype(np.float64), "life": life.astype(np.float64),
            "colour": colour.astype(np.intp), "glow": glow.astype(np.float32)}  # fmt: skip


def _slot_row(topo: dict[str, Any], slot: int, alignments: float, thinning: float) -> dict[str, Any] | None:
    """The row that starts in a slot, or None. No row starts while a great alignment is on."""
    if alignments <= 0.01 or len(topo["posts"]) < 3:
        return None
    rng = np.random.default_rng(slot % 2**63)
    t0 = (slot + 0.4 * rng.random()) * _SLOT_S
    if rng.random() > 0.55 + 0.45 * alignments:
        return None
    if any(-2.0 < t0 - te < 5.0 for _, te in _events(t0, alignments)):
        return None
    posts = topo["posts"]
    ok = _members(topo, t0, thinning)[posts] > 0.5
    angle = 2.0 * math.pi * math.fmod(t0 / 233.0, 1.0) + 0.6 * (rng.random() - 0.5)  # turns once in 233 s
    row = posts[_longest_row(topo["where"][posts], ok, angle, rng)]
    if len(row) == 0:
        return None
    if rng.random() < 0.5:
        row = row[::-1]
    k = len(row)
    j = np.arange(k)
    start = t0 + j * _HOP_S
    life = (k - 1 - j) * _HOP_S + _HOLD_S
    return _group(row, start, life, np.full(k, min(k, 7) - 3), np.ones(k))


def _event_rows(topo: dict[str, Any], j: int, t0: float) -> dict[str, Any] | None:
    """Great alignment j: the longest row along a new direction, then every slice at its step, outward from it."""
    posts, where = topo["posts"], topo["where"]
    if len(posts) < 3:
        return None
    rng = np.random.default_rng(j % 2**63)
    angle = math.fmod(j * _GOLDEN_ANGLE, 2.0 * math.pi)  # directions a golden angle apart
    lead = posts[_longest_row(where[posts], np.ones(len(posts), bool), angle, rng)]
    if len(lead) == 0:
        return None
    d = np.array([math.cos(angle), math.sin(angle)])
    u = where @ d
    k = len(lead)
    step = (u[lead[-1]] - u[lead[0]]) / (k - 1)
    slow = 0.7  # the leader rings slowly
    # Every unit within a slice of a whole step from the leader answers: a shifted progression is a progression.
    n = (u - u[lead[0]]) / step
    near = np.abs(n - np.round(n)) * abs(step) <= _SLICE
    near[lead] = False
    ans = np.flatnonzero(near)
    lag = np.maximum(0.0, np.maximum(-np.round(n[ans]), np.round(n[ans]) - (k - 1)))  # whole steps beyond the leader
    done = t0 + slow * (k - 1) + 0.6
    start = np.concatenate([t0 + np.arange(k) * slow, done + _HOP_S * lag])
    end = done + _HOP_S * (lag.max() if len(lag) else 0.0) + 2.5
    life = np.maximum(end - start, 2.5)
    life[k:] = 2.5
    colour = np.concatenate([np.full(k, min(k, 7) - 3), np.full(len(ans), min(k, 7) - 3)])
    glow = np.concatenate([np.ones(k), np.full(len(ans), 0.6)])
    return _group(np.concatenate([lead, ans]), start, life, colour, glow)


def _alive(topo: dict[str, Any], tt: float, alignments: float, thinning: float) -> dict[str, Any] | None:
    """Every row near tt, merged. Rebuilt when a new slot starts."""
    slot = math.floor(tt / _SLOT_S)
    events = [(j, t0) for j, t0 in _events(tt, alignments) if -1.0 < tt - t0 < 24.0]
    tag = (slot, tuple(j for j, _ in events), round(alignments, 3), round(thinning, 3))
    if topo["live"] is not None and topo["live"][0] == tag:
        return topo["live"][1]
    cache = topo["slots"]
    for old in [s for s in cache if s[0] < slot - 64 or s[0] > slot + 2]:
        del cache[old]
    back = int(math.ceil((_KMAX * _HOP_S + _HOLD_S + _FADE_S) / _SLOT_S)) + 1
    groups = []
    for s in range(slot - back, slot + 2):  # one slot ahead, so a row that starts before the next rebuild is in
        ck = (s, tag[2], tag[3])
        if ck not in cache:
            cache[ck] = _slot_row(topo, s, alignments, thinning)
        if cache[ck] is not None:
            groups.append(cache[ck])
    for j, t0 in events:
        if j not in topo["events"]:
            topo["events"] = {i: g for i, g in topo["events"].items() if i >= j - 1}  # two may overlap
            topo["events"][j] = _event_rows(topo, j, t0)
        if topo["events"][j] is not None:
            groups.append(topo["events"][j])
    out = None
    if groups:
        out = {name: np.concatenate([g[name] for g in groups]) for name in ("unit", "start", "life", "colour", "glow")}
    topo["live"] = (tag, out)
    return out


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Erdős Constellations onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    alignments = float(np.clip(params.get("alignments", DEFAULTS["alignments"]), 0.0, 1.0))
    thinning = float(np.clip(params.get("thinning", DEFAULTS["thinning"]), 0.0, 1.0))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))
    # Asked for once a second: the helper hashes every LED id on each call. The engine makes a new ctx for
    # each frame out of the same arrays, so the arrays are what is compared.
    gids, ids, led_index = (getattr(ctx, name, None) for name in ("global_ids", "controller_ids", "led_indices"))
    held = _LIVE.get("extras")
    if held is None or held[0] is not xyz or held[1] is not gids or abs(tt - held[2]) > 1.0:
        held = _LIVE["extras"] = (xyz, gids, tt, _EXTRAS.scene_extras(ctx))
    extras = held[3]

    topo = _LIVE.get("topo")
    ref = (xyz, ids, led_index)
    if topo is None or any(a is not b for a, b in zip(topo["ref"], ref)) or topo["key"][2] != extras["token"]:
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        wiring = hashlib.blake2b(digest_size=8)
        if ids is not None and led_index is not None and len(ids) == n and len(led_index) == n:
            wiring.update("\0".join(map(str, ids)).encode())
            wiring.update(np.ascontiguousarray(led_index, dtype=np.int64).tobytes())
        key = (hashlib.blake2b(pts.tobytes(), digest_size=8).digest(), wiring.digest(), extras["token"])
        if topo is None or topo["key"] != key:
            topo = _LIVE["topo"] = _build_topology(pts, ctx, key)
        topo["ref"] = ref

    # ── The set: every unit lit as one, crimson for members on a violet ground ──────────────────
    m = _members(topo, tt, thinning)
    turn = 7.0 * _wave(tt, 233.0) + 5.0 * _wave(tt, 89.0, 0.4)  # the palette drifts by hue rotation only
    phase = 2.0 * math.pi * math.fmod(tt / 89.0, 1.0)  # the three ball sizes take turns
    w = [(1.0 + math.cos(phase - 2.0 * math.pi * i / 3.0)) / 3.0 for i in range(3)]
    crowd = topo["crowd"][0] * w[0] + topo["crowd"][1] * w[1] + topo["crowd"][2] * w[2]
    bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, glint = params.get("_music_tail", (0.0, 0.0, 0.0))
    if beat or swell or treble or wake or glint:
        # The beat and its echo are a quarter wave apart, sweeping warmth along the posts.
        angle = math.tau * math.fmod(tt / 233.0, 1.0)
        along = topo["where"] @ [math.cos(angle), math.sin(angle)]
        phase = along * (math.tau / (6 * _STEP_MAX)) - math.tau * math.fmod(tt / 6.0, 1.0)
        turn += (22.0 * swell + 12.0 * beat) * np.cos(phase) + 15.0 * wake * np.sin(phase)
        turn += 7.0 * (treble * np.cos(2.0 * phase) + glint * np.sin(2.0 * phase))
    member = _at_hue(21.0 + turn - 14.0 * crowd, _EVEN) * (_MEMBER * (1.0 + 0.06 * bass))
    ground = _at_hue(305.0 + turn - 12.0 * crowd, _EVEN) * (_GROUND * (1.0 + 0.05 * mid))
    colour = (ground + (member - ground) * m[:, None]).astype(np.float32)

    # ── Rows: posts lit ice cyan one after another, whiter for a longer row ─────────────────────
    live = _alive(topo, tt, alignments, thinning)
    if live is not None:
        # Carry the cyan leading edges smoothly into the next post on a swell.
        since = tt - live["start"] + _HOP_S * (0.3 * beat + 0.5 * swell)
        lit = (_ss(0.0, _RISE_S, since) * (1.0 - _ss(0.0, _FADE_S, since - live["life"]))).astype(np.float32)
        on = lit > 0.0
        if on.any():
            unit, lit, since = live["unit"][on], lit[on], since[on]
            # At its landing a post flashes toward white, then settles to its row's colour.
            flash = (np.exp(-np.maximum(since - _RISE_S, 0.0) / 1.2) * live["glow"][on]).astype(np.float32)
            tone = _ROW_RGB[live["colour"][on]]
            tone = tone + (_ICE_WHITE - tone) * (0.7 * flash)[:, None]
            # A post comes and goes through blue-violet: cyan half laid over crimson would be grey.
            tone = _VIA + (tone - _VIA) * lit[:, None]
            # Where rows share a unit, the more lit one weighs more, so the colour moves smoothly between them.
            units = topo["units"]
            pull = lit * lit + np.float32(1e-6)
            weight = np.zeros(units, dtype=np.float32)
            mixed = np.zeros((units, 3), dtype=np.float32)
            amount = np.zeros(units, dtype=np.float32)
            np.add.at(weight, unit, pull)
            np.add.at(mixed, unit, tone * pull[:, None])
            np.maximum.at(amount, unit, lit)
            u = np.unique(unit)
            colour[u] = colour[u] + (mixed[u] / weight[u, None] - colour[u]) * amount[u, None]  # laid over, never added

    rgb = colour[topo["unit"]] * topo["gain"]
    out = np.empty((n, 3), dtype=np.float32)
    out[topo["order"]] = np.minimum(rgb * np.float32(255.0), np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
