"""Aureate Manifold: one living field of light that learns the shape of the venue.

The mode never looks at LED order. On first sight of a venue it links every LED to its neighbours
within a few LED pitches, bridges the gaps between islands, and measures everything as shortest-path
distance through that graph. Height counts more than plan distance, so fronts of light lie nearly
level, the one direction that reads from outside on hanging strands.

  * Indigo night lies over everything. Nothing ever switches off or dims for an event.
  * Currents travel outward from a few wells: a pale rim, a body in teal to cyan, and a tail whose hue
    slides through blue into the night. Where the currents of two wells meet they fold into each
    other. The wells open and close over minutes, so the flow keeps reorganising.
  * A violet counterfield pools round other sites and always holds the smaller share of the venue.
    Breathing spreads outward from those pools, so regions breathe out of step, and at times in step.
  * About one current in three is aureate: a gold crown with a white-gold core across its whole front,
    and a wake that runs through coral and rose to violet. Which currents are aureate follows the
    golden-ratio sequence, so they come neither evenly nor in clumps.
  * Gold sites are placed by greedy minimisation of a Riesz energy over graph distance, with a bonus
    for bends and tips, so they never clump. In a revelation a gold ring with a white-gold edge
    spreads from one site over the living scene. Now and then every site answers in turn.

Nothing loops. Periods stand in golden-ratio ratios, events come from a hash of an unbounded slot
counter and visit the sites in golden-ratio order, and the clock is wall time, so no evening and no
restart replays another. `AUREATE_MANIFOLD_T0` pins the clock start to replay one. Output is linear
light (the controllers run with gamma correction off).

Mathematical sources (github.com/openai/math, catalogue of 2026-12-04, read as raw research data):
  * Family 090, "Universal optimality of the triangular lattice" (2026-09-23): minimisers of Riesz
    energies. Borrowed as an algorithm. The site placement here is greedy and on a graph, which no
    theorem of that family covers.
  * Family 017, "The irrationality exponent of pi is 2" (2026-09-24, Lean-checked): ratios that
    rationals approximate badly never come close to locking. Design principle only. The mode uses the
    golden ratio, for which the fact is classical.
The wells, the folds and the breathing are original engineering, not physics.
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

NAME = "Aureate Manifold"
DESCRIPTION = (
    "A living field that discovers the venue's own geometry: teal and cyan currents travel from wells that "
    "open and close, a violet counterfield pools and drifts, and now and then a current arrives crowned in "
    "gold or a gold ring spreads from a point. It follows the shape of the installation and never repeats."
)
DEFAULTS = {
    "speed": 1.0,
    "revelation": 0.6,
    "counterfield": 0.5,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
# The clock and the venue's graph live here, not in ctx.state. Studio clears ctx.state each time a controller
# drops or returns, and a clock or a graph rebuilt at that moment shows on the lights as a jump or a freeze.
# shortcut: one clock for the process, so two engines in one process share it. Key it by engine if that changes.
_LIVE: dict[str, Any] = {}
_T0_ENV = "AUREATE_MANIFOLD_T0"  # pins the clock start so previews and tests are repeatable

_LINK = 12.0  # graph link radius in LED pitches: wide enough that light crosses between near strands
_LEVEL = 4.0  # height counts this much more than plan distance
# One current, crest to crest, in pitches of path length: 13 LEDs up a strand. A strand must hold about
# three currents at once, or the whole venue brightens and dims together as they pass.
_WAVE_LEDS = 52.0
_WAVE_S = 10.0  # seconds for a current to travel its own length
_BREATH = 0.07  # depth of the breathing, kept shallow so the venue never seems to dim
_WELLS = 5
_POOLS = 4
_SITES = 13
_SOFT = 6.0  # sharpness of the fold where the currents of two wells meet
_RING_LEDS = 72.0  # how far a gold ring spreads from its site, in pitches of path length
_BLOOM_S = 34.0 * _PHI / 2.0  # slot length of the single revelations
_GRAND_S = 233.0  # slot length of the revelations that every site answers

# Position inside one current, 0 at its leading edge: pale rim, bright body, a long tail, then night.
# The tail does not only dim: its hue slides toward the indigo of the night.
# Both ends meet at the same low level and the same hue, so a current never switches on or off: it swells
# out of the night over a second and sinks back into it over several.
_U_X = np.array([0.0, 0.10, 0.16, 0.24, 0.40, 0.65, 0.92, 1.0])
_LUT_X = np.linspace(0.0, 1.0, 1024)
_LVL = np.interp(_LUT_X, _U_X, [0.10, 0.80, 1.0, 0.97, 0.70, 0.46, 0.14, 0.10]).astype(np.float32)
_RIM = np.interp(_LUT_X, _U_X, [0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]).astype(np.float32)
_TAIL = np.interp(_LUT_X, _U_X, [1.0, 0.0, 0.0, 0.0, 0.45, 0.85, 1.0, 1.0]).astype(np.float32)
# An aureate current: its hue climbs out of the night through violet, rose and coral to a gold crown, then
# runs back the same way in a long wake. It holds gold only at the bright crown, because dim gold is brown.
_CROWN = np.interp(_LUT_X, [0.0, 0.05, 0.12, 0.26, 0.34, 1.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]).astype(np.float32)
_WAKE = (256.0 + 255.0 * np.interp(_LUT_X, [0.0, 0.04, 0.08, 0.12, 0.26, 0.33, 0.43, 0.60, 0.82, 1.0], [1.0, 0.55, 0.25, 0.0, 0.0, 0.25, 0.55, 0.85, 1.0, 1.0])).astype(np.float32)
_RAMP = np.linspace(0.0, 1.0, 256)

_GOLD = np.array([1.0, 0.56, 0.03], dtype=np.float32)
_WHITE_GOLD = np.array([1.0, 0.84, 0.50], dtype=np.float32)
_NIGHT_HUE = 281.0
_NIGHT_LEVEL = 0.22

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB.

    Each is the most saturated light the LEDs can make at that hue. Hues lighter than `lightness`
    are driven lower, so cyan does not outshine blue and violet.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.86)


def _at_hue(deg: Any) -> np.ndarray:
    """Colour of a hue angle (scalar or array), interpolated between table entries."""
    u = np.asarray(deg, dtype=np.float64) % 360.0 * 2.0
    i = np.floor(u).astype(np.intp)
    f = (u - i)[..., None]
    return _VIVID[i % 720] * (1.0 - f) + _VIVID[(i + 1) % 720] * f


_NIGHT = (_at_hue(_NIGHT_HUE) * _NIGHT_LEVEL).astype(np.float32)
_WARM = _at_hue(68.0 + (_NIGHT_HUE - 360.0 - 68.0) * _RAMP)  # gold, coral, rose, violet, night


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _h01(tag: str, k: int) -> float:
    """Hash of a slot counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _turn(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Phase in radians of a slow cycle, reduced in float64 so months of uptime lose no precision."""
    return _TWO_PI * math.fmod(tt / period_s + offset, 1.0)


def _drift(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Slow drift in [0, 1] from two cycles a golden ratio apart, so its envelope never repeats."""
    return 0.5 + 0.25 * (math.sin(_turn(tt, period_s, offset)) + math.sin(_turn(tt, period_s * _PHI, 2.4 * offset)))


def _clock_start(t: float) -> float:
    """Wall-clock time of engine time zero. It is set once, so the picture runs on unbroken while engine time does."""
    pin = os.environ.get(_T0_ENV)
    clock = _LIVE.get("clock")
    if clock is None or clock[2] != pin or t < clock[1] - 1.0:  # first frame, or the engine clock restarted
        clock = _LIVE["clock"] = [float(pin) if pin is not None else time.time() - t, t, pin]
    clock[1] = t
    return clock[0]


def _build_topology(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    n = len(pts)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    rad = _LINK * pitch

    # The graph: every pair of LEDs within the link radius, then the shortest bridge from each
    # island to the rest until the venue is one piece, so light can cross a gap but never teleports.
    g = tree.sparse_distance_matrix(tree, rad, output_type="coo_matrix")
    keep = g.row != g.col
    rows, cols, dist = g.row[keep], g.col[keep], np.maximum(g.data[keep], 1e-3 * pitch)
    while True:
        adj = sparse.csr_matrix((dist, (rows, cols)), shape=(n, n))
        adj = adj.maximum(adj.T)
        count, label = csgraph.connected_components(adj, directed=False)
        if count == 1:
            break
        for c in range(count):
            inside = np.flatnonzero(label == c)
            outside = np.flatnonzero(label != c)
            gap, j = cKDTree(pts[outside]).query(pts[inside])
            a = int(np.argmin(gap))
            rows, cols = np.append(rows, inside[a]), np.append(cols, outside[j[a]])
            dist = np.append(dist, max(float(gap[a]), 1e-3 * pitch))
    edges = adj.tocoo()
    cost = np.linalg.norm((pts[edges.row] - pts[edges.col]) * np.array([1.0, _LEVEL, 1.0]), axis=1)
    path = sparse.csr_matrix((np.maximum(cost, 1e-3 * pitch), (edges.row, edges.col)), shape=(n, n))

    # Bend: how far an LED sits from the middle of its neighbours. High at tips, corners and edges.
    w = adj.copy()
    w.data = np.exp(-2.0 * np.square(w.data / rad))
    deg = np.maximum(np.asarray(w.sum(axis=1)).ravel(), 1e-9)
    bend = np.linalg.norm(np.asarray(w @ pts) / deg[:, None] - pts, axis=1) / rad

    # Gold sites by greedy Riesz repulsion over graph distance (s = 1, softened by four LEDs). Only LEDs
    # with company qualify, so a ring always has strands to spread through.
    crowd = np.asarray(tree.query_ball_point(pts, 0.3 * _RING_LEDS * pitch, return_length=True))
    bend = bend - 1e6 * (crowd < np.median(crowd))
    sites = [int(np.argmax(bend))]
    site_d: list[np.ndarray] = []
    energy = np.zeros(n)
    while True:
        d = csgraph.dijkstra(path, directed=False, indices=sites[-1]) / pitch
        site_d.append(d)
        energy += 1.0 / (d + 4.0)
        if len(sites) == min(_SITES, n):
            break
        sites.append(int(np.argmin(energy - 0.05 * bend)))
    span = float(max(d.max() for d in site_d))
    wave = max(_WAVE_LEDS, span / 12.0)  # pitches per current

    # Wells: the heart of the venue (least mean distance to the sites) and the first sites round it.
    # Pools of the counterfield take the next sites.
    heart = csgraph.dijkstra(path, directed=False, indices=int(np.argmin(np.mean(site_d, axis=0)))) / pitch
    wells = np.stack([heart] + site_d[: _WELLS - 1]) / wave
    pools = np.stack((site_d[_WELLS - 1 :] or site_d)[:_POOLS]) / wave

    counts = np.asarray(tree.query_ball_point(pts, 0.5 * rad, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    near_site = [np.flatnonzero(d < _RING_LEDS + 8.0) for d in site_d]

    return {
        "key": key,
        "ref": None,
        # exp(-6 d) per well, so the soft minimum over wells is one product and one log a frame.
        # shortcut: distance saturates 100 currents from every well, raise the clip for venues that long.
        "well_exp": np.exp(-_SOFT * np.minimum(wells, 100.0)),
        "pool_exp": np.exp(-_SOFT * np.minimum(pools, 100.0)),
        "site_idx": near_site,
        "site_d": [d[i].astype(np.float32) for d, i in zip(site_d, near_site)],
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0))[:, None],
    }


def _grand(k: int, revelation: float) -> tuple[float, bool]:
    """Start time of the grand revelation in slot k, and whether it happens."""
    return (k + 0.25 + 0.5 * _h01("grand", k)) * _GRAND_S, revelation > 0.01 and _h01("grand-on", k) < 0.3 + 0.7 * revelation


def _events(tt: float, revelation: float, sites: int) -> tuple[list[tuple[int, float]], float]:
    """Gold rings alive at tt as (site, age in seconds), and how far a grand revelation draws the venue's breathing together."""
    out: list[tuple[int, float]] = []
    together = 0.0
    k = math.floor(tt / _GRAND_S)
    for kg in (k - 1, k):
        t0, on = _grand(kg, revelation)
        if on and -8.0 < tt - t0 < 0.62 * sites + 19.5:
            # Every site answers, a golden-ratio step apart in the list, so each bloom lands far from the one before.
            together = float(_ss(-8.0, -1.0, tt - t0) * (1.0 - _ss(0.62 * sites + 5.5, 0.62 * sites + 19.5, tt - t0)))
            start = int(_h01("grand-site", kg) * sites)
            out += [((start + int(j * sites / _PHI + 0.5)) % sites, tt - t0 - 0.62 * j) for j in range(sites)]
    kb = math.floor(tt / _BLOOM_S)
    for j in (kb - 1, kb):
        if revelation > 0.01 and _h01("bloom-on", j) < 0.25 + 0.6 * revelation:
            out.append((int(math.fmod(j / _PHI, 1.0) * sites), tt - (j + 0.2 + 0.6 * _h01("bloom", j)) * _BLOOM_S))
    return [(s, age) for s, age in out if 0.0 < age < 8.5], together


def _soft_min(tt: float, table: np.ndarray, period_s: float, depth: float) -> np.ndarray:
    """Distance to the nearest open source. Each source opens and closes on its own slow drift."""
    shut = np.exp([-_SOFT * depth * _drift(tt, period_s * _PHI ** (0.5 * i), 0.137 * i + 0.05) for i in range(len(table))])
    return (np.log(shut @ table) * (-1.0 / _SOFT)).astype(np.float32)


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Aureate Manifold onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    revelation = float(np.clip(params.get("revelation", DEFAULTS["revelation"]), 0.0, 1.5))
    counterfield = float(np.clip(params.get("counterfield", DEFAULTS["counterfield"]), 0.0, 1.5))

    t_local = float(t) * max(0.0, float(params.get("speed", 1.0)))
    tt = t_local + _clock_start(t_local)

    topo = _LIVE.get("topo")
    if topo is None or topo["ref"] is not xyz:  # the engine passes one array per scene, so hashing every frame is waste
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
        if topo is None or topo["key"] != key:
            topo = _build_topology(pts, key)
            _LIVE["topo"] = topo
        topo["ref"] = xyz

    # ── Slow scalars: how full the currents are, how much violet, how closely regions breathe together ──
    events, drawn = _events(tt, revelation, len(topo["site_idx"]))
    bass, _, high = params.get("_audio", (0.0, 0.0, 0.0))
    beat, swell, sparkle = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    full = 0.65 + 0.35 * _drift(tt, 233.0, 0.1)
    full += (1.0 - full) * 0.22 * bass
    violet = min(0.9, counterfield * (0.3 + 0.5 * _drift(tt, 181.0, 0.4)))
    together = max(float(_ss(0.55, 0.95, _drift(tt, 127.0, 0.7))), drawn)

    # ── Currents: distance to the nearest open well, and the position of each LED inside its current ──
    pool = _soft_min(tt, topo["pool_exp"], 163.0, 2.4)
    born = math.floor(tt / _WAVE_S)  # number of the current now leaving the wells
    u = np.float32(tt / _WAVE_S - born) - _soft_min(tt, topo["well_exp"], 199.0, 4.0)
    # Push the current outward along the graph, keeping its crown and wake together.
    u += np.float32(0.030 * beat + 0.060 * swell)
    # The pools hold the crest a little longer.
    if echo != beat:
        u += np.float32(0.023 * (echo - beat)) * np.exp(-np.maximum(pool, 0.0))
    crest = np.floor(u)  # 0 for the newest current, -1 for the one before it, and so on outward
    u -= crest
    ix = (u * np.float32(1023.0)).astype(np.intp)
    # A few currents are aureate. Their numbers follow the golden-ratio sequence, so they come neither evenly nor in clumps.
    aureate = np.mod(np.float32(math.fmod(born / _PHI, 1.0)) + crest * np.float32(1.0 / _PHI), np.float32(1.0)) < 0.5 * revelation
    level = _LVL[ix]
    level = level * (np.float32(full) + np.float32(1.0 - full) * level)
    # Breathing spreads outward from the pools. When the venue breathes together, the lag closes.
    breath = np.cos(np.float32(_turn(tt, 13.0)) - np.float32(2.6 * (1.0 - together)) * pool)
    level = level * (np.float32(1.0 - _BREATH) + np.float32(_BREATH) * breath)

    # ── Colour: one ordered hue axis from the body hue through blue and indigo to the counterfield hue ──
    body_hue = 196.0 + 20.0 * math.sin(_turn(tt, 89.0))
    counter_hue = 314.0 + 18.0 * math.sin(_turn(tt, 89.0 * _PHI, 0.3))
    vivid = np.concatenate([_at_hue(body_hue + (counter_hue - body_hue) * _RAMP), _WARM]).astype(np.float32)
    indigo = (_NIGHT_HUE - body_hue) / (counter_hue - body_hue)  # where the night's hue sits on that axis
    k = int((n - 1) * 0.5 * violet)
    edge = float(np.partition(pool, k)[k])  # the pools hold the smaller share of the venue
    side = _ss(edge + 0.12, edge - 0.12, pool)
    hi = np.where(aureate, _WAKE[ix], (side + (np.float32(indigo) - side) * _TAIL[ix]) * np.float32(255.0)).astype(np.intp)
    # High notes trail the crown into its wake. The rim vanishes at both ends of a wave.
    rim_ix = ix
    if sparkle:
        rim_ix = (np.maximum(u - np.float32(0.035 * sparkle), 0.0) * np.float32(1023.0)).astype(np.intp)
    rim = (np.float32(0.42 + 0.04 * high) * _RIM[rim_ix])[:, None]  # the rim of a current pales toward white
    rgb = (vivid.take(hi, axis=0) * (1.0 - rim) + rim) * level[:, None]
    # The night under a pool takes the counterfield hue and glows a little more, so a pool reads as a place.
    night = (_NIGHT + (vivid[255] * np.float32(1.5 * _NIGHT_LEVEL) - _NIGHT) * _RAMP[:, None]).astype(np.float32)
    rgb += night.take((side * np.float32(255.0)).astype(np.intp), axis=0) * (1.0 - np.float32(0.7) * level)[:, None]

    # ── Gold ────────────────────────────────────────────────────────────────────────────────────
    # The rim of an aureate current is gold at full drive with a white-gold core. Gold driven lower turns ochre.
    gold = aureate * _CROWN[ix] * np.minimum(np.float32(1.0), np.float32(2.0) * level)
    white = np.float32(0.6) * _RIM[rim_ix] * gold
    # Revelations: a gold ring with a white-gold edge spreads from a site, over the living scene. Nothing dims for it.
    if events:
        soft = np.float32(0.07 * _RING_LEDS)
        for site, age in events:
            idx, d = topo["site_idx"][site], topo["site_d"][site]
            grow = age / 8.5
            grow += (0.28 * beat + 0.18 * sparkle) * grow * (1.0 - grow)
            front = np.float32(_RING_LEDS * (1.0 - (1.0 - grow) ** 1.5))  # quicker at first, then it settles
            thick = np.float32(0.12 * _RING_LEDS * (1.0 - _ss(0.5, 1.0, grow)))  # the ring thins as it slows
            # Edges stay soft while the ring is fast and sharpen as it slows. Gold at part strength is ochre,
            # so the ring fades only in its first and last second, when it is a small seed or a thin sliver.
            fade = np.float32(_ss(0.0, 0.7, age) * (1.0 - _ss(7.5, 8.5, age)))
            edge = np.float32(max(1.2, soft * (1.0 - grow) ** 0.25))
            ring = _ss(front + edge, front - edge, d) * _ss(front - thick - 2.0 * edge, front - thick, d) * fade
            core = np.exp(-np.square((d - front + edge) / edge)) * np.float32(0.7 * (1.0 - _ss(0.5, 0.85, grow)))
            if age < 3.0:
                core = np.maximum(core, _ss(2.0 * soft, 0.5 * soft, d) * np.float32(1.0 - _ss(1.6, 3.0, age)))
            core *= fade
            white[idx] = np.maximum(white[idx], core)
            gold[idx] = np.maximum(gold[idx], np.maximum(ring, core))
    white, gold = white[:, None], gold[:, None]
    rgb = np.maximum(rgb * (1.0 - gold), (_GOLD * (1.0 - white) + _WHITE_GOLD * white) * gold)

    # ── Dense-cluster damping and a clean dark floor ────────────────────────────────────────────
    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
