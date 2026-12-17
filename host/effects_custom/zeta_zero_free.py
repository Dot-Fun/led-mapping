"""Nothing Left to Chance: wide clouds of guessing that each draw in to one star.

Source: github.com/openai/math, family 003, "The Quasi-Riemann Hypothesis" (5 October 2026, the companion proof
written with human help). It claims that no Dirichlet L-function, the Riemann zeta function among them, has a zero
with real part above 11/12. The paper is a machine-written manuscript that nobody outside OpenAI has checked, and
this module reads it as such. The mode shows what would follow. It proves nothing.

What the result unlocks. To take a square root modulo a prime p (elliptic-curve keys and error-correcting codes do
this all the time) a computer first needs one number that is not a square mod p. Half of all numbers qualify, so
computers guess at random, and that works. But nobody could prove that counting 2, 3, 5, ... finds one soon: the
proven range was about p^0.15. With the zero-free half-plane the first such number lies below a fixed power of
log p, so the counted search is certain to end fast. The same fact gives a proven Miller primality test, rules out
Landau-Siegel zeros and puts a power-saving error on prime counts in every progression. The theorem changes what
is proven, not what is observed: for the primes used here the first non-square is 3, 5, 7, 11 or 13 either way.

Each part of the picture is one object of that story:

  * A cloud is one question: a real prime p near 10^18, chosen from the wall clock, and the space a search for a
    non-square mod p must cover while nothing better is known. It is a wandering ball 0.7 to 1 unit across,
    brightest at its heart, with a brighter shell at its rim, on a low ground of another hue. Cloud sizes are symbolic.
  * The bright knots that flare and fade inside a cloud are the guesses. Three are alive at once. Each is one
    random candidate a, and it takes one hue when a is a square mod p and another when it is not. They never
    settle, because no single guess is certain.
  * The collapse is the theorem. The cloud's edge rushes in from every side to one twelfth of its radius, the width
    of the zero-free strip, and the spread of hue closes to one hue.
  * The star is the guarantee, the accent of this mode: its hue at full drive paled toward white, with a white
    core of a few LEDs. On the wire through it the counted search runs for that p: one bead each for 2, 3, 5, ...
    in the star's hue, and the first non-square locks in the opposite hue. When it locks the star bursts out to
    the cloud's old size and settles back.
  * Then the square root exists. The two roots r and p - r of 2 mod p (found by Tonelli-Shanks with that
    non-square) leave as a pair of comets in opposite directions along the wiring. The larger root runs farther:
    80 + 160 r / p LEDs one way and 80 + 160 (p - r) / p the other.

The venue is shared out among five slots as territories, so the forest, the stairs and the tent each hold a cloud
of their own and only a few large clouds are alive at once. A slot asks one question after another, each at a new
place in its territory. The ground between clouds runs at about a quarter of a cloud's heart, in a hue a third of
the wheel away, so every strand stays plainly lit and each cloud stands as a body that can be seen to collapse. The next question's ground spreads
from its seed while the old cloud collapses.

Colour, in OKLab hue and linear light. The colour territory of this mode is one arc of 120 degrees for each
question. The cloud takes one end of the arc and the low ground the end farther from yellow, because dim yellow
reads olive on these lights. Uncertainty is a spread of hue: a cloud spreads 40 degrees from its heart toward the
ground's end. Certainty is one hue: at the collapse the spread closes on one hue at full drive. Each question
steps its arc from the last question asked by a golden-ratio share of the wheel, skipping the gold band from 60 to
130 degrees, which belongs to other modes. So neighbouring clouds differ strongly in hue, the venue holds several
hue families at once, and the sequence never repeats. Hues are driven to equal light, and a warm ground runs at
higher drive. The two roots are opposites, so one comet takes the star's hue and the other its complement, as does
the bead that answers. That complement appears nowhere else. Colours of different hue are laid over one another
and never added.

The golden ratio does structural work. The slots' periods stand in powers of phi, so their collapses never fall
into step. Each new question steps the hue by a golden-ratio share of the wheel, and steps through its territory's
seeds in golden-ratio steps, so it lands far from the last in place and in hue. The guess hops and the drift of each cloud use periods in ratio phi.

Nothing loops. Primes, seeds, guesses and hues all come from hashes of slot counters that the wall clock drives,
so no evening replays another. Nothing is a function of height or of a viewpoint: every form is a ball, a point or
a runner on a wire. Output is linear light.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.vq import kmeans2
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

NAME = "Nothing Left to Chance"
DESCRIPTION = (
    "Wide clouds of shifting colour drift through the lights, with bright guesses flaring and fading inside them. "
    "One after another a cloud draws in to a single star, a short row of beads counts along the wire through it, "
    "and two comets run away from each other along the wiring. It is what a proof about the zeros of the zeta "
    "function would give computing: a search that is certain to end. It never repeats."
)
DEFAULTS = {
    "speed": 1.0,
    "restless": 0.7,
    "flare": 0.7,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_TWO_PI = 2.0 * math.pi
_SLOTS = 5
_PERIODS = [34.0 * _PHI ** (k / _SLOTS) for k in range(_SLOTS)]  # seconds from one question of a slot to the next
_OFFSETS = [math.fmod(k / _PHI, 1.0) for k in range(_SLOTS)]
# One question's life, in periods of its slot: it swells while the question before it collapses, and its star and
# comets outlast the start of the next.
_U_BORN, _U_FALL, _U_LOCK, _U_END = -0.12, 0.76, 0.92, 1.5
_STRIP = 1.0 / 12.0  # the star's radius over the cloud's: the width of the zero-free strip
_ARC = 20.0  # half the spread of hue in a cloud, degrees
_SPREAD = 120.0  # degrees from a cloud's hue to the ground's: a far neighbour, clearly unlike the cloud
_OLIVE = 92.0  # OKLab hue of dim yellow, which reads olive on these lights, so the ground keeps away from it
_LEVEL = 1.0  # drive of a cloud at its heart
_RIM = 0.35  # drive of a cloud's body toward its rim
_SHELL = 0.4  # a brighter shell at the rim, so the edge shows and can be seen to rush in
_FILL = 0.25  # drive of the ground between clouds: a quarter of a cloud's heart, so a cloud is a body and no strand goes black
_X = np.linspace(0.0, 1.5, 256, dtype=np.float32)  # distance from a cloud's heart over its radius
_HEART = np.minimum(_RIM + (_LEVEL - _RIM) * np.exp(-2.6 * np.square(_X)) + _SHELL * np.exp(-np.square((_X - 0.93) / 0.18)), 1.0).astype(np.float32)  # its drive, heart to rim
_GUESSES = 3  # guesses alive in a cloud at once
_BEAD_S = 0.8  # seconds per candidate of the counted search
_BEAD_GAP = 10  # LEDs from one bead to the next
_BEAD_W = np.array([0.5, 0.85, 1.0, 1.0, 1.0, 0.85, 0.5])  # a bead's light along the wire
_COMET_V = 20.0  # LEDs per second
_COMET_J = np.arange(-56, 13)
_RAY_J = np.arange(-14, 15)
_RAY = np.exp(-np.square(_RAY_J / 6.5)).astype(np.float32)  # the star's light along its own wire
# The clock-free parts of a venue and the live questions are kept here, not in ctx.state, which Studio clears often.
_LIVE: dict[str, Any] = {}

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float, floor: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB, each the most saturated light at that hue.

    Hues lighter than `lightness` are driven lower, and hues darker than `floor` (blue, violet) take a little
    white, so a blue cloud holds its own beside a cyan one.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    lo, hi = np.zeros(len(rgb)), np.ones(len(rgb))
    for _ in range(14):  # bisect the share of white that lifts each hue to the floor
        mid = 0.5 * (lo + hi)
        dark = (np.cbrt((rgb + (1.0 - rgb) * mid[:, None]) @ _RGB_LMS.T) @ _LMS_LAB[0]) < floor
        lo, hi = np.where(dark, mid, lo), np.where(dark, hi, mid)
    rgb = (rgb + (1.0 - rgb) * hi[:, None]) * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1).astype(np.float32)


_VIVID = _wheel(0.82, 0.5)
# Clouds: blue gives less light than cyan or magenta at the same drive, so each hue is driven to even that out.
_CLOUD = (_VIVID * np.clip(0.47 / _VIVID.mean(axis=1, keepdims=True), 0.8, 1.28)).astype(np.float32)


def _at_hue(deg: float) -> np.ndarray:
    return _VIVID[int(deg * 2.0) % 720]


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _s1(a: float, b: float, x: float) -> float:
    u = min(1.0, max(0.0, (x - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


def _h01(tag: str, *k: int) -> float:
    """Hash of integer counters to [0, 1). The counters are unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


# ── The arithmetic ──────────────────────────────────────────────────────────────────────────────────
_SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _is_prime(n: int) -> bool:
    """Miller's test on the first twelve primes, which is a proof for n below 3.3e24."""
    if n < 2:
        return False
    for q in _SMALL:
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in _SMALL:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _first_non_square(p: int) -> int:
    """The least prime that is not a square mod p (Euler's criterion), or 0 when none is below 14."""
    return next((a for a in _SMALL[:6] if pow(a, (p - 1) // 2, p) == p - 1), 0)


def _sqrt2(p: int, z: int) -> int:
    """A square root of 2 mod p by Tonelli-Shanks, given a non-square z. 2 must be a square mod p."""
    q, s = p - 1, 0
    while q % 2 == 0:
        q, s = q // 2, s + 1
    m, c, t, r = s, pow(z, q, p), pow(2, q, p), pow(2, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2, i = t2 * t2 % p, i + 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


def _prime_for(m: int, least: int) -> tuple[int, int, int]:
    """The first prime after 10^18 + 10^6 m whose first non-square is at least `least`: (p, non-square, root of 2)."""
    x = 10**18 + 10**6 * abs(m) + 1
    while True:
        if x % 8 in (1, 7) and _is_prime(x):  # 2 is a square mod p exactly when p is 1 or 7 mod 8
            z = _first_non_square(x)
            if z >= least:
                return x, z, _sqrt2(x, z)
        x += 2


# ── The venue ───────────────────────────────────────────────────────────────────────────────────────
def _wire_order(n: int, ctx: Any) -> np.ndarray:
    """LEDs in the order the wiring visits them: controller by controller, then by index along the strip."""
    cids, lidx = getattr(ctx, "controller_ids", None), getattr(ctx, "led_indices", None)
    if cids is None or lidx is None or len(cids) != n or len(lidx) != n:
        return np.arange(n)
    return np.lexsort((np.asarray(lidx), np.unique(np.asarray(cids, dtype=str), return_inverse=True)[1]))


def _build_topology(pts: np.ndarray, order: np.ndarray) -> dict[str, Any]:
    n = len(pts)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    near = near[np.isfinite(near) & (near > 1e-6)]
    pitch = float(np.median(near)) if len(near) else 1.0
    counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))

    # The venue is shared out among the slots as territories (k-means from a farthest-point start), so every
    # structure of the site always holds a cloud of its own.
    k = _SLOTS if n >= 4 * _SLOTS and float(np.ptp(pts, axis=0).max()) > 1e-6 else 1
    start = [int(np.argmin(np.linalg.norm(pts - np.median(pts, axis=0), axis=1)))]
    far = np.linalg.norm(pts - pts[start[0]], axis=1)
    while len(start) < k:
        start.append(int(np.argmax(far)))
        far = np.minimum(far, np.linalg.norm(pts - pts[start[-1]], axis=1))
    centres, label = kmeans2(pts.astype(np.float64), pts[start].astype(np.float64), minit="matrix", iter=12) if k > 1 else (pts[start].astype(np.float64), np.zeros(n, dtype=np.intp))

    # Seeds sit where the wire runs unbroken for a way on both sides, so the counted search has a wire to run on.
    cuts = np.flatnonzero(np.linalg.norm(np.diff(pts[order], axis=0), axis=1) > 4.0 * pitch) + 1
    edges = np.concatenate([[0], cuts, [n]])
    pos = np.arange(n)
    seg = np.searchsorted(edges, pos, side="right")
    room = np.empty(n, dtype=np.intp)
    room[order] = np.minimum(pos - edges[seg - 1], edges[seg] - 1 - pos)
    seeds, spans, members = [], [], []
    for j in range(_SLOTS):
        mine = np.flatnonzero(label == j % k)
        members.append(mine if j < k else mine[:0])  # each LED is filled by one slot
        if len(mine) == 0:
            mine = pos
        away = np.linalg.norm(pts[mine] - centres[j % k], axis=1)
        span = float(np.percentile(away, 80.0))
        inner = away <= 0.7 * span + 1e-9
        pick = next((g for g in (mine[inner & (room[mine] >= need)] for need in (30, 12, 0)) if len(g) >= 3), mine)
        rank_of = np.empty(n, dtype=np.intp)
        rank_of[order] = pos
        seeds.append(pick[np.argsort(rank_of[pick])])  # in wiring order, so golden-ratio steps through it spread out
        spans.append(span)
    rank = np.empty(n, dtype=np.intp)
    rank[order] = pos
    return {
        "pts": pts, "tree": tree, "pitch": pitch, "order": order, "rank": rank, "seeds": seeds, "spans": spans, "members": members,
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0))[:, None],
        "base": np.zeros((n, 3), dtype=np.float32), "base_epoch": [None] * _SLOTS, "q": {},
    }  # fmt: skip


def _topology(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    topo = _LIVE.get("topo")
    refs = (xyz, getattr(ctx, "controller_ids", None), getattr(ctx, "led_indices", None))
    if topo is None or any(a is not b for a, b in zip(topo["refs"], refs)):  # the engine passes the same arrays each frame
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        order = _wire_order(len(pts), ctx)
        key = hashlib.blake2b(pts.tobytes() + order.astype(np.int64).tobytes(), digest_size=8).digest()
        if topo is None or topo["key"] != key:
            topo = _build_topology(pts, order)
            topo["key"] = key
            _LIVE["topo"] = topo
        topo["refs"] = refs
    return topo


def _question(topo: dict[str, Any], slot: int, epoch: int) -> dict[str, Any]:
    """Everything fixed about one question: its prime, its place, its hue, and the LEDs it can reach."""
    q = topo["q"].get((slot, epoch))
    if q is not None:
        return q
    pts, tree, order, n = topo["pts"], topo["tree"], topo["order"], len(topo["pts"])
    m = epoch * _SLOTS + slot
    least = (3, 3, 3, 5, 5, 7)[int(_h01("least", slot, epoch) * 6.0)]
    p, z, root = _prime_for(m, least)
    seeds = topo["seeds"][slot]
    seed = int(seeds[int(math.fmod(abs(epoch) / _PHI, 1.0) * len(seeds))])
    c0 = pts[seed]
    # A cloud fills the heart of its territory and leaves ground round it, a ball several strands wide.
    pitch = topo["pitch"]
    radius = float(np.clip(topo["spans"][slot] * (0.68 + 0.2 * _h01("size", slot, epoch)), 8.0 * pitch, 24.0 * pitch))
    reach = tree.query(c0, k=min(n, 6))[0] if n > 1 else np.zeros(1)
    idx = np.sort(np.asarray(tree.query_ball_point(c0, 1.6 * radius + pitch), dtype=np.intp))
    flare_r = 0.8 * radius
    fidx = np.sort(np.asarray(tree.query_ball_point(c0, 3.4 * flare_r), dtype=np.intp))
    # Each question has its own arc, a golden-ratio step from the last question asked, so neighbouring clouds
    # differ strongly. Cloud hues skip the gold band (60 to 130), which belongs to other modes. The low ground takes
    # the end of the arc farther from olive.
    hue = 130.0 + 290.0 * math.fmod(abs(m) / _PHI, 1.0)
    olive = lambda h: abs((h - _OLIVE + 180.0) % 360.0 - 180.0)  # noqa: E731
    ground = hue + _SPREAD if olive(hue + _SPREAD) >= olive(hue - _SPREAD) else hue - _SPREAD
    mine = topo["members"][slot]
    fill_d = np.linalg.norm(pts[mine] - c0, axis=1).astype(np.float32)
    # The ground of a territory is brighter round the question's seed and turns 36 degrees along the arc outward.
    fill_r = float(fill_d.max()) if len(mine) else 0.0
    gx = np.clip(fill_d / max(fill_r, 1e-6), 0.0, 1.0)
    warm = 1.0 + 0.45 * max(0.0, math.cos(math.radians(ground - 45.0))) ** 2  # a warm ground runs at higher drive, or it reads brown

    # The counted search: one bead for each prime up to the first non-square, on both sides of the star.
    primes = [a for a in _SMALL if a <= z]
    o0 = int(topo["rank"][seed])
    half = len(_BEAD_W) // 2
    bead = np.array([side * (_BEAD_GAP * (i + 1) + j) for i in range(len(primes)) for side in (1, -1) for j in range(-half, half + 1)])
    yes = np.repeat(np.arange(len(primes)) == len(primes) - 1, 2 * len(_BEAD_W))
    core = np.tile(np.exp(-np.square(np.arange(-half, half + 1) / 1.2)), 2 * len(primes)) * yes
    frac = root / p
    phase = [_TWO_PI * _h01("drift", slot, epoch, a) for a in range(6)]
    q = {
        "p": p, "z": z, "root": root, "seed": seed, "c0": c0.astype(np.float32), "radius": radius, "hue": hue,
        "idx": idx, "rel": pts[idx] - c0, "rel2": np.sum(np.square(pts[idx] - c0), axis=1), "fidx": fidx,
        "core_r": max(min(_STRIP * radius, float(reach[-1])), 1.5 * pitch), "fd": np.linalg.norm(pts[fidx] - c0, axis=1),
        "flare_r": flare_r, "found_s": _BEAD_S * len(primes),
        "bead_idx": order[(o0 + bead) % n], "bead_t": np.repeat(_BEAD_S * (np.arange(len(primes)) + 0.5), 2 * len(_BEAD_W)),
        "bead_w": np.tile(_BEAD_W, 2 * len(primes)), "bead_yes": yes, "bead_core": core,
        "o0": o0, "ray_idx": order[(o0 + _RAY_J) % n], "runs": (80.0 + 160.0 * frac, 80.0 + 160.0 * (1.0 - frac)),
        "fill_d": fill_d, "fill_r": fill_r, "fill": _CLOUD.take((2.0 * (ground + 36.0 * (gx - 0.5))).astype(np.intp) % 720, axis=0) * (_FILL * (1.2 - 0.4 * gx) * warm)[:, None],
        "toward": 1.0 if (ground - hue) % 360.0 < 180.0 else -1.0,  # which way round the wheel the ground lies
        "phase": phase, "hop_s": 1.9 * _PHI ** ((slot % 3) / 2.0), "guess": {},
    }  # fmt: skip
    if len(topo["q"]) > 6 * _SLOTS:
        topo["q"].clear()
    topo["q"][(slot, epoch)] = q
    return q


def _guess(q: dict[str, Any], slot: int, epoch: int, i: int) -> tuple[np.ndarray, float]:
    """Guess number i of a question: where the knot stops, as a point in the unit ball, and which end of the arc it takes."""
    hit = q["guess"].get(i)
    if hit is None:
        a = 2 + int(_h01("a", slot, epoch, i) * 1e9)  # the candidate
        az, cz = _TWO_PI * _h01("az", slot, epoch, i), 2.0 * _h01("cz", slot, epoch, i) - 1.0
        sz = math.sqrt(1.0 - cz * cz)
        where = np.array([sz * math.cos(az), cz, sz * math.sin(az)], dtype=np.float32) * np.float32(0.8 * _h01("rad", slot, epoch, i) ** (1.0 / 3.0))
        if len(q["guess"]) > 4 * _GUESSES:
            q["guess"].clear()
        hit = q["guess"][i] = (where, -1.0 if pow(a, (q["p"] - 1) // 2, q["p"]) == 1 else 1.0)
    return hit


def _knots_at(q: dict[str, Any], slot: int, epoch: int, age: float) -> list[tuple[np.ndarray, float, float]]:
    """The guesses alive at `age` seconds: each flares at one random candidate, fades, and the next starts elsewhere."""
    out = []
    for j in range(_GUESSES):
        a = age / q["hop_s"] + j / _GUESSES
        i = math.floor(a)
        f = a - i
        where, side = _guess(q, slot, epoch, i * _GUESSES + j)
        out.append((where, side, _s1(0.0, 0.22, f) * (1.0 - _s1(0.5, 0.95, f))))
    return out


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Nothing Left to Chance onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    restless = float(np.clip(params.get("restless", DEFAULTS["restless"]), 0.0, 1.5))
    flare = float(np.clip(params.get("flare", DEFAULTS["flare"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))
    topo = _topology(xyz, ctx)
    pitch, order = topo["pitch"], topo["order"]

    # ── The ground: each territory holds the edge colour of its question. A new question spreads from its seed. ──
    base, growing = topo["base"], []
    for slot in range(_SLOTS):
        mine = topo["members"][slot]
        if len(mine) == 0:
            continue
        ph = tt / _PERIODS[slot] + _OFFSETS[slot]
        settled = math.floor(ph - (_U_BORN + 0.17))  # the newest question that has spread over its whole territory
        if topo["base_epoch"][slot] != settled:
            topo["base_epoch"][slot] = settled
            base[mine] = _question(topo, slot, settled)["fill"]
        spread = (ph - (settled + 1) - _U_BORN) / 0.17
        if spread > 0.0:
            growing.append((mine, _question(topo, slot, settled + 1), spread))
    rgb = base.copy()
    for mine, q, spread in growing:
        soft = max(6.0 * pitch, 0.3 * q["fill_r"])
        front = spread * (q["fill_r"] + soft)
        rgb[mine] += (1.0 - _ss(front - soft, front, q["fill_d"]))[:, None] * (q["fill"] - rgb[mine])

    # ── Which questions are alive. The oldest is painted last, so a collapse uncovers the younger clouds under it. ──
    alive = []
    for slot in range(_SLOTS):
        period = _PERIODS[slot]
        ph = tt / period + _OFFSETS[slot]  # float64: years of uptime leave microseconds of resolution
        e0 = math.floor(ph)
        for epoch in (e0 - 1, e0, e0 + 1):
            u = ph - epoch
            if _U_BORN < u < _U_END:
                alive.append((-(epoch - _OFFSETS[slot]) * period, slot, epoch, u))
    alive.sort()

    _, mid, high = params.get("_audio", (0.0, 0.0, 0.0))
    kick, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, tide, glint = params.get("_music_tail", (0.0, 0.0, 0.0))
    stars = []
    for _, slot, epoch, u in alive:
        q = _question(topo, slot, epoch)
        hue = q["hue"]
        period = _PERIODS[slot]
        since_lock = (u - _U_LOCK) * period
        gone = _s1(q["found_s"] + 3.0, q["found_s"] + 6.5, since_lock)
        if since_lock > -1.5:
            stars.append((q, since_lock, gone, hue))
        if gone >= 1.0:
            continue

        # ── The cloud: a ball whose hue spreads from its heart to its edge, and whose edge rushes in at the collapse ──
        fall = _s1(_U_FALL, _U_LOCK, u)  # eased at both ends, so the rushing edge never jumps a strand in one frame
        calm = 1.0 - fall
        grown = _s1(_U_BORN, _U_BORN + 0.17, u)
        r = q["radius"] * grown * (1.0 - (1.0 - _STRIP) * fall)
        # Draw the shell towards its star on the downbeat. Leave the final collapse undisturbed.
        # The knots move first, then pull the hazy outer shell inward behind them.
        knot_radius = r * (1.0 - calm * (0.11 * kick + 0.08 * swell))
        r *= 1.0 - calm * (0.06 * kick + 0.05 * echo + 0.08 * tide)
        ph = q["phase"]
        drift = [math.sin(_TWO_PI * math.fmod(tt / (8.0 * _PHI ** (a / 3.0)), 1.0) + ph[a]) + 0.6 * math.sin(_TWO_PI * math.fmod(tt / (13.0 * _PHI ** (a / 3.0)), 1.0) + ph[a + 3]) for a in range(3)]
        centre = np.array(drift, dtype=np.float32) * np.float32(0.2 * q["radius"] * calm * min(1.0, restless / 0.7))
        # The guesses: each flares on one random candidate, in one end of the arc for a square and the other for a
        # non-square, and fades while the next flares somewhere else.
        gain = min(1.0, restless / 0.7) * calm * grown
        knots = [(centre + w * np.float32(knot_radius), side, env * gain) for w, side, env in _knots_at(q, slot, epoch, (u - _U_BORN) * period)] if gain > 0.02 else []
        dots = q["rel"] @ np.stack([centre] + [k[0] for k in knots], axis=1)
        d2 = q["rel2"] - 2.0 * dots[:, 0] + np.float32(centre @ centre)
        dist = np.sqrt(np.abs(d2))
        ix = np.minimum(dist * np.float32(170.0 / max(r, 1e-6)), np.float32(255.0)).astype(np.intp)  # into _X

        settled = fall == 0.0 and grown == 1.0 and gone == 0.0
        tables = q.get("tables") if settled else None
        if tables is None:
            fade = np.float32((1.0 - gone) * _s1(_U_BORN, _U_BORN + 0.04, u))
            # Heart to rim the hue spreads toward the ground's end of the arc. At the collapse it closes to one hue.
            hues = (np.float32(2.0 * hue) + np.float32(2.0 * _ARC * calm * q["toward"]) * (np.float32(2.0) * np.minimum(_X, np.float32(1.0)) - np.float32(1.0))).astype(np.intp) % 720
            tables = fade, _CLOUD.take(hues, axis=0) * (_HEART + (1.0 - _HEART) * np.float32(fall**1.5))[:, None]
            if settled:
                q["tables"] = tables
        # A cloud hides what is behind it out to its rim, then fades over a quarter of its radius, but never over
        # less than four LEDs, so a shrinking edge never jumps a strand in one frame.
        alpha = (np.float32(1.0) - _ss(r, r + max(0.25 * r, 4.0 * pitch), dist)) * tables[0]
        col = tables[1].take(ix, axis=0)
        size = np.float32(-1.0 / ((0.28 + 0.02 * mid + 0.10 * glint) * r + 1.5 * pitch) ** 2)
        for k, (knot, side, w) in enumerate(knots):
            if w > 0.01:
                glow = np.exp((q["rel2"] - 2.0 * dots[:, k + 1] + np.float32(knot @ knot)) * size) * np.float32(w)
                spark = _at_hue(hue - q["toward"] * (_ARC + 25.0) if side > 0 else hue + q["toward"] * 0.5 * _ARC)
                col = col + glow[:, None] * ((spark + (1.0 - spark) * np.float32(0.4)) - col)

        idx = q["idx"]
        under = rgb[idx]
        rgb[idx] = under + alpha[:, None] * (col - under)

    # ── Stars, drawn over everything: the flare, the counted search on the wire, and the two roots leaving ──
    for q, since_lock, gone, hue in stars:
        found = q["found_s"]
        own, other = _at_hue(hue), _at_hue(hue + 180.0)
        lit = (0.6 * _s1(-1.5, 0.3, since_lock) + 0.4 * _s1(found - 0.3, found + 0.2, since_lock) * (1.0 - _s1(found + 1.0, found + 4.0, since_lock))) * (1.0 - gone)
        # Colours of different hue are laid over one another, never added or maxed: either would pale them.
        if flare > 0.0 and gone < 1.0:
            # When the counted search answers, the star bursts out to the cloud's old size and settles back.
            burst = _s1(found - 0.4, found + 0.3, since_lock) * (1.0 - _s1(found + 0.6, found + 3.2, since_lock)) * (1.0 - gone)
            size = q["flare_r"] * (0.35 + 0.35 * lit + 1.1 * burst) * min(1.0, flare / 0.7)
            size *= 1.0 + 0.055 * high
            glow = np.float32(min(1.0, 1.5 * lit + burst)) * np.exp(np.square(q["fd"]) * np.float32(-1.0 / size**2))
            white = np.float32(lit) * (0.65 * np.exp(np.square(q["fd"]) * np.float32(-1.0 / q["core_r"] ** 2)) + (0.3 + 0.15 * burst) * np.exp(np.square(q["fd"]) * np.float32(-1.0 / ((3.5 + 0.25 * q["radius"] / q["core_r"] * burst) * q["core_r"]) ** 2)))  # a white core of a few LEDs in a pale halo
            fidx = q["fidx"]
            under = rgb[fidx]
            pale = own / own.max() * np.float32(0.7) + np.float32(0.3)  # the star is the accent: its own hue at full drive, paled toward white
            rgb[fidx] = under + glow[:, None] * (pale + (1.0 - pale) * white[:, None] - under)
            # On these thin strands a ball that small is two or three LEDs, so the star also shines along its wire.
            ray = _RAY * np.float32(min(1.0, 1.6 * lit) * min(1.0, flare / 0.7))
            ridx = q["ray_idx"]
            under = rgb[ridx]
            rgb[ridx] = under + ray[:, None] * (pale + (1.0 - pale) * (0.5 * _RAY)[:, None] - under)

        yes = q["bead_yes"]
        show = (_ss(0.0, 0.6, since_lock - q["bead_t"]) * q["bead_w"] * (1.0 - _s1(found + 3.0, found + 5.5, since_lock)))[:, None]
        bidx = q["bead_idx"]
        under = rgb[bidx]
        rgb[bidx] = under + show * (np.where(yes[:, None], other + (1.0 - other) * (0.5 * q["bead_core"])[:, None], own) - under)

        run = since_lock - found
        for direction, length, hue in ((1, q["runs"][0], own), (-1, q["runs"][1], other)):
            lasts = length / _COMET_V
            if flare > 0.0 and 0.0 < run < lasts:
                at = _COMET_V * run + 5.0 * treble + 3.0 * echo
                x = _COMET_J - (at - math.floor(at))  # LEDs ahead of the head
                shape = np.where(x > 0.0, np.clip(1.0 - x / 11.0, 0.0, 1.0), np.exp(x / 16.0)) * (_s1(0.0, 0.8, run) * (1.0 - _s1(0.72 * lasts, lasts, run)) * min(1.0, flare / 0.7))
                cidx = order[(q["o0"] + direction * (math.floor(at) + _COMET_J)) % n]
                under = rgb[cidx]
                rgb[cidx] = under + shape[:, None] * (hue + (1.0 - hue) * (0.35 * np.exp(-np.square((x + 1.0) / 2.5)))[:, None] - under)

    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
