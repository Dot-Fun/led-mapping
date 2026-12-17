"""Slack or Tight: a thread that walks the wires, and thirteen questions that make the walk needless.

Source: github.com/openai/math, family 380, two manuscripts of 2026-11-24. They are machine-written and not
yet checked by anyone outside OpenAI, so read every claim below as "the paper claims".
  * "Strongly polynomial linear programming". For max{c.x : Ax <= b} with real data, a deterministic
    algorithm finds the exact answer in a number of steps set by the numbers of variables and constraints
    alone. This would answer Smale's ninth problem.
  * "Superpolynomial graph diameter of simple polytopes". On some polytopes even the shortest path along
    edges between two corners is longer than any polynomial in the number of faces.

The unlock. Before, every exact method either walked the edges of the polytope from corner to corner, with
no polynomial bound for any rule of walking, or ran for a time that grew with the size of the numbers. The
second paper says no walk can be saved. The first paper does not walk. It asks of each constraint "tight at
the answer, or slack?", changes the unit of a coordinate until a tiny entry is large enough to read, and then
gets the exact answer by linear algebra. The count of questions never changes. This is a guarantee, not a
faster solver for today's schedules and routes. The mode is named for the question it asks.

What each part of the picture is. The form is the wiring of the venue itself, and nothing is laid over it.

  * The wiring is the graph of the polytope. LEDs next to each other on a wire are joined, and the wires are
    joined to each other at the fewest places that make them one network. A corner of the polytope is a
    place in the venue.
  * The thread is the walk, the simplex method. It starts at a far place and follows the shortest route
    through the wiring to the answer. That route is still long, because a wire climbs and descends every
    strand it meets. The thread stays lit along its whole length. Its colour tells its age: a white-hot
    head, then pale lavender and orchid, down to a deep violet at the oldest end, so the strands of the route
    show the order of the walk. Dashes march along it to the head. It never cuts across open space, and the start is
    always too far away for the thread to arrive before the answer does.
  * The wiring is cut into 13 parts, each one continuous length of wire. A part is a constraint. In each
    problem every part is asked once, on a steady beat of 3.4 s. The asked part swells in brightness (the
    change of unit that makes a small entry visible), and a front of colour runs along its wire from end to
    end and leaves the answer behind it. So the answered share of the venue counts up by one part on each
    beat, from 1 to 13.
  * Wire not yet asked is restless: short violet beads hurry along it and brighten as its question comes
    near. Slack wire is loose: long rose beads drift along it, each with a bright head and a deep tail. A
    part is tight or slack and never both (complementary slackness), so the two answers never mix.
  * Three faces meet at a corner of a simple polytope in three dimensions. So exactly three parts are tight:
    the three whose wire passes the answer place. Tight wire is gold, and its gold runs in dashes down the
    wires toward the answer place. By the third tight answer three streams of gold close on one place.
  * After the thirteenth answer a ball of white gold opens where the streams meet. Nothing has travelled to
    it. The thread, still far away, lets go and fades into the wires. Then the wires forget one by one, the
    slack ones first and the tight ones last, and the count starts again on a new problem while the ball
    still glows as an ember.

Colour (OKLab hue angles, linear light, the controllers run with gamma correction off):
  * Scheme: a field on one arc of the wheel, from indigo to rose, with gold as its accent. Not asked is
    indigo to violet, about 283 (never under 266, where blue turns azure): the colour of what is not known yet. Tight
    is orange 62 to gold 88: what holds. Slack is magenta to rose, about 345.
  * An answer is a hue rotation along the wire, never a cross-fade in RGB. Both answers turn the same way
    from violet. A slack wire stops short at rose, because the constraint has room to spare. A tight wire
    turns on through red to gold, because the constraint holds with nothing to spare.
  * The thread cools from white heat at its head through pale lavender and orchid 314 to deep violet 298 at
    its old end, at falling drive. The walk is the old method: what it walked long ago sinks back toward the
    violet of what is not known, and only its head is hot. Its orchid sits between the indigo of unasked
    wire and the magenta of slack wire, and its pale head is lighter than any wire, so it reads on all three.
  * Each of the 13 parts has its own shade inside its state, a golden-ratio step from the last part, over
    20 degrees of indigo, 26 of rose and 10 of gold. So the parts can be told apart and counted.
  * Lightness plan: every bead and dash grades from a dim deep tail to a bright light head, so no strand
    holds one flat colour. Light hues are driven lower (OKLab L capped at 0.86) and no colour emits more
    than 1.4 full channels. Gold never falls under 62% drive, because dim gold is brown. Wire not yet
    asked is a low indigo glow, about an eighth of gold's drive and never off: what is not known yet is
    the dark the answers stand on. Answered wire is at least twice as bright, so the count reads from
    every side, and the asked part swells to about twice its brightness while its front runs.
  * Accent rule: white heat only on the head of the thread, white gold only in the ball at the answer,
    both at full drive.
  * The whole scheme drifts a few degrees over minutes.

The golden ratio does the counting and the spacing: 13 parts and up to 13 places, bead lengths of 13, 34
and 55 LEDs, gold dashes 21 LEDs apart and a ball of 377 LEDs (Fibonacci numbers), the order of the
questions steps through the parts 8 at a time (13 / phi), the answer place steps through the list of places
by 1 / phi, the shade of a part steps by 1 / phi, and a problem lasts 89 / phi seconds.

Nothing loops. All time comes from the wall clock, and the answer, the start of the walk, the order of the
questions and the direction of every front come from the hash of the unbounded problem number. LEDMAP_T0
pins the clock for previews and tests.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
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

NAME = "Slack or Tight"
DESCRIPTION = (
    "A thread of light winds along the real wires, up one strand and down the next, and grows longer and longer "
    "on its way to a place it never seems to reach. Meanwhile the wiring is asked thirteen questions on a steady "
    "beat, one length of wire at a time. On the thirteenth the place lights up by itself."
)
DEFAULTS = {
    "speed": 1.0,
    "thread": 1.0,
    "restless": 0.6,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
# Studio clears ctx.state each time a controller drops or returns, so the venue cache lives here.
_LIVE: dict[str, Any] = {}

_PARTS = 13
_PLACES = 13
_CYCLE_S = 89.0 / _PHI  # one problem, 55 s
_ASK_S = 44.2  # the questions fill this much of a problem: 3.4 s each for 13 parts
_FRONT_AT, _FRONT_RUN, _TURN_S = 0.4, 2.4, 1.6  # a front starts, runs its wire, and each LED takes this long to turn
_BALL = (_ASK_S, 47.6, 52.0, 64.0)  # the answer opens, is full, starts to fade, is gone (in the next problem)
_FORGET = (46.2, 0.36, 49.6, 0.3)  # slack wires forget one by one from here at this step, then the tight ones
_THREAD_END = (46.0, 54.0)  # the thread lets go
_WALK_RATE = 17.0  # LEDs per second
_CABLE, _MEET, _REACH = 5.0, 13.0, 21.0  # in pitches: the most a gap in a wire costs the walker, how near three parts
# must pass to make a place, and the radius of the answer ball
_SWELL = 1.2

_HUE_ASK = (283.0, 10.0, 10.0)  # unasked wire: indigo to violet. Middle hue, spread over the parts, shift at a bead's head
_HUE_SLACK = (345.0, 13.0, 12.0)  # slack wire: magenta to rose, in the same three numbers
_HUE_TIGHT = (422.0, 5.0, 26.0)  # tight wire: orange 62 between dashes and gold 88 on them
_LUT_N = 1024
_THREAD_HUE = ([0.0, 0.5, 1.0], [314.0, 306.0, 298.0])  # share of its length behind the head: orchid to deep violet
_GOLD = np.array([1.0, 0.56, 0.03], dtype=np.float32)
_WHITE_GOLD = np.array([1.0, 0.84, 0.50], dtype=np.float32)
_WHITE_HOT = np.array([1.0, 0.86, 1.0], dtype=np.float32)  # the head of the thread: white with a breath of violet
_POWER = 1.4  # most light a colour may emit, in full channels

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """Colours at even half-degree steps of OKLab hue over two turns, as linear RGB.

    Each is the most saturated light the LEDs can make at that hue. Hues lighter than `lightness` are
    driven lower, so gold does not outshine indigo, and no hue draws more than `_POWER` channels.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    rgb = rgb * np.minimum(1.0, _POWER / rgb.sum(axis=1))[:, None]
    grid = np.arange(720) * 0.5
    one = np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)
    return np.concatenate([one, one]).astype(np.float32)  # hues from 0 to 720, so no lookup needs a modulo


_VIVID = _wheel(0.86)


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _bead_table(rise: float, power: float) -> np.ndarray:
    """One bead of light over one wavelength: a quick rise at the head, which leads, and a long tail behind it."""
    behind = 1.0 - (np.arange(_LUT_N) + 0.5) / _LUT_N
    return (_ss(0.0, rise, behind) * np.clip((1.0 - behind) / (1.0 - rise), 0.0, 1.0) ** power).astype(np.float32)


_QUICK, _COMET, _MARCH = _bead_table(0.3, 1.5), _bead_table(0.14, 2.0), _bead_table(0.25, 1.0)


def _h01(tag: str, k: int) -> float:
    """Hash of a problem number to [0, 1). The number is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _frac(x: float) -> float:
    return x - math.floor(x)


def _drift(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Slow drift in [-1, 1] from two cycles a golden ratio apart, so its envelope never repeats."""
    return 0.5 * (math.sin(_TWO_PI * _frac(tt / period_s + offset)) + math.sin(_TWO_PI * _frac(tt / (period_s * _PHI) + 2.4 * offset)))


def _digest(*parts: bytes) -> bytes:
    return hashlib.blake2b(b"\0".join(parts), digest_size=8).digest()


def _build(pts: np.ndarray, ctx: Any, key: bytes) -> dict[str, Any]:
    n = len(pts)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0

    # ── Wires: one per controller output, in wire order ─────────────────────────────────────────
    ids = getattr(ctx, "controller_ids", None)
    idx = getattr(ctx, "led_indices", None)
    wire = np.zeros(n, dtype=np.int64)
    led = np.arange(n, dtype=np.int64)
    if ids is not None and idx is not None and len(ids) == n and len(idx) == n:
        led = np.asarray(idx, dtype=np.int64)
        names, code = np.unique(np.asarray(ids), return_inverse=True)
        buses = getattr(ctx, "bus_lengths", None) or {}
        bus = np.zeros(n, dtype=np.int64)
        for c, name in enumerate(names):
            ends = np.cumsum(buses.get(str(name)) or [])
            if len(ends) > 1:
                bus[code == c] = np.searchsorted(ends, led[code == c], side="right")
        wire = code * 64 + np.minimum(bus, 63)
    order = np.lexsort((led, wire))
    same = wire[order][1:] == wire[order][:-1]
    seq = np.empty(n, dtype=np.int64)
    seq[order] = np.arange(n)

    # ── The graph: neighbours on a wire, and the fewest joints that make the wires one network ────
    gap = np.linalg.norm(np.diff(pts[order], axis=0), axis=1) / pitch if n > 1 else np.zeros(0)
    rows, cols = order[:-1][same], order[1:][same]
    cost = np.clip(gap[same], 1.0, _CABLE)  # a cable between two strands costs the walker a few steps
    codes, w = np.unique(wire, return_inverse=True)
    if len(codes) > 1:
        # Each wire joins the others where it comes closest. A spanning tree keeps the shortest of these joints,
        # so there is one way from any wire to any other and the walk cannot dodge the long stretches.
        best: dict[tuple[int, int], tuple[float, int, int]] = {}
        for c in range(len(codes)):
            inside, outside = np.flatnonzero(w == c), np.flatnonzero(w != c)
            far, j = cKDTree(pts[outside]).query(pts[inside])
            other = w[outside[j]]
            for o in np.unique(other):
                a = int(np.argmin(np.where(other == o, far, np.inf)))
                pair = (min(c, int(o)), max(c, int(o)))
                if pair not in best or far[a] < best[pair][0]:
                    best[pair] = (float(far[a]), int(inside[a]), int(outside[j[a]]))
        pairs = list(best)
        span = sparse.csr_matrix(([best[p][0] + 1e-9 for p in pairs], ([p[0] for p in pairs], [p[1] for p in pairs])), shape=(len(codes),) * 2)
        tree_r, tree_c = csgraph.minimum_spanning_tree(span).nonzero()
        joint = np.array([best[(int(a), int(b))][1:] for a, b in zip(tree_r, tree_c)], dtype=np.int64).reshape(-1, 2)
        rows, cols, cost = np.append(rows, joint[:, 0]), np.append(cols, joint[:, 1]), np.append(cost, np.full(len(joint), 2.0))
    while True:  # wires that touch nothing get one bridge to the nearest wire, so every place can be reached
        graph = sparse.csr_matrix((cost, (rows, cols)), shape=(n, n))
        graph = graph.maximum(graph.T)
        count, label = csgraph.connected_components(graph, directed=False)
        if count == 1:
            break
        for c in range(count):
            inside, outside = np.flatnonzero(label == c), np.flatnonzero(label != c)
            far, j = cKDTree(pts[outside]).query(pts[inside])
            a = int(np.argmin(far))
            rows, cols = np.append(rows, inside[a]), np.append(cols, outside[j[a]])
            cost = np.append(cost, float(np.clip(far[a] / pitch, 1.0, _CABLE)))

    # ── Parts: the wiring cut into equal lengths, at the end of a wire where one is near ─────────
    m = int(np.clip(n // 34, 1, _PARTS))
    ends = np.flatnonzero(~same) + 1
    cuts: list[int] = []
    for j in range(1, m):
        c = j * n / m
        if len(ends):
            e = int(ends[np.argmin(np.abs(ends - c))])
            if abs(e - c) < 0.5 * n / m and e > (cuts[-1] if cuts else 0) + 0.4 * n / m and e < n - 0.4 * n / m * (m - j):
                c = e
        cuts.append(max(int(round(c)), (cuts[-1] if cuts else 0) + 1))
    part = np.searchsorted(cuts, seq, side="right")
    start = np.concatenate([[0], cuts]).astype(np.int64)
    size = np.diff(np.concatenate([start, [n]]))
    along = (seq - start[part]) / np.maximum(size[part] - 1, 1)  # 0 at one end of the part's wire, 1 at the other

    # ── Places: where three parts pass within reach of each other, spread through the venue ──────
    reach, meet = _REACH * pitch, _MEET * pitch
    to_part = np.stack([cKDTree(pts[part == p]).query(pts)[0] for p in range(m)], axis=1)
    tight_n = 3 if m >= 4 else 1
    third = np.partition(to_part, tight_n - 1, axis=1)[:, tight_n - 1]
    crowd = np.asarray(tree.query_ball_point(pts, meet, return_length=True))
    cand = np.flatnonzero((third <= max(meet, float(np.percentile(third, 25.0)))) & (crowd >= np.median(crowd)))
    cand = cand if len(cand) else np.arange(n)
    places = [int(cand[np.argmin(third[cand])])]
    apart = np.linalg.norm(pts[cand] - pts[places[0]], axis=1)
    while len(places) < _PLACES and float(apart.max()) > 1.3 * meet:
        places.append(int(cand[np.argmax(apart)]))
        apart = np.minimum(apart, np.linalg.norm(pts[cand] - pts[places[-1]], axis=1))
    if len(places) == 1 and n > 1:  # a walk needs somewhere to start
        places.append(int(np.argmax(np.linalg.norm(pts - pts[places[0]], axis=1))))
    walk, back = csgraph.dijkstra(graph, directed=False, indices=places, return_predecessors=True)
    # The ball at a place: its nearest 377 LEDs within reach, so a dense corner does not get a far bigger ball.
    near_d, near_i = tree.query(pts[places], k=min(377, n), distance_upper_bound=reach)
    near_d, near_i = near_d.reshape(len(places), -1), near_i.reshape(len(places), -1)
    balls = [i[np.isfinite(d)].astype(np.intp) for d, i in zip(near_d, near_i)]
    ball_d = [(d[np.isfinite(d)] / max(float(d[np.isfinite(d)].max()), 1e-6)).astype(np.float32) for d in near_d]

    # Where a walk to each place may start: the farthest places, and only those too far to reach before the answer.
    far = []
    for i in range(len(places)):
        by_length = np.argsort(-walk[i, places])[: max(1, min(4, len(places) - 1))]
        long = by_length[walk[i, places][by_length] > _WALK_RATE * (_THREAD_END[0] + 2.0)]
        far.append(long if len(long) else by_length[:1])

    q = seq.astype(np.float64)  # position along the wiring in LEDs, for the ripples
    way = np.where(part % 2 == 0, 1.0, -1.0)  # beads run one way on a part and the other way on the next
    crowd6 = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float64)
    excess = np.maximum(1.0, crowd6 / (2.5 * max(1.0, float(np.median(crowd6)))))
    return {
        "key": key,
        "refs": None,
        "parts": m,
        "part": part.astype(np.intp),
        "along": along.astype(np.float32),
        "q13": np.mod(way * q / 13.0, 1.0).astype(np.float32),
        "q34": np.mod(way * q / 34.0, 1.0).astype(np.float32),
        "part_hue": np.array([2.0 * _frac((p + 1) / _PHI) - 1.0 for p in range(m)], dtype=np.float32),
        "places": places,
        "tight": [np.argsort(to_part[p])[:tight_n] for p in places],
        "far": far,
        "walk": walk,
        "back": back,
        "balls": balls,
        "ball_d": ball_d,
        "routes": {},
        "problems": {},
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * 255.0).astype(np.float32)[:, None],
    }


def _venue(xyz: np.ndarray, ctx: Any) -> dict[str, Any]:
    refs = (xyz, getattr(ctx, "controller_ids", None), getattr(ctx, "led_indices", None))
    topo = _LIVE.get("topo")
    if topo is not None and topo["refs"] is not None and all(a is b for a, b in zip(topo["refs"], refs)):
        return topo  # the engine passes the same arrays every frame, so hashing them each time is waste
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    wires = b""
    if refs[1] is not None and refs[2] is not None:
        buses = getattr(ctx, "bus_lengths", None) or {}
        wires = _digest("\0".join(map(str, refs[1])).encode(), np.ascontiguousarray(refs[2]).tobytes(), repr(sorted(buses.items())).encode())
    key = _digest(pts.tobytes(), wires)
    if topo is None or topo["key"] != key:
        topo = _LIVE["topo"] = _build(pts, ctx, key)
    topo["refs"] = refs
    return topo


def _route(topo: dict[str, Any], a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """LEDs on the shortest route from place a to place b, and how far along the route each one is."""
    hit = topo["routes"].get((a, b))
    if hit is None:
        back, node, path = topo["back"][a], topo["places"][b], []
        while node >= 0:
            path.append(node)
            node = int(back[node])
        leds = np.array(path[::-1], dtype=np.intp)
        hit = topo["routes"][(a, b)] = (leds, topo["walk"][a, leds])
    return hit


def _problem(topo: dict[str, Any], k: int) -> dict[str, Any]:
    """Everything about problem k: its answer, its walk and the order of its questions. A pure function of k."""
    hit = topo["problems"].get(k)
    if hit is not None:
        return hit
    m, places = topo["parts"], len(topo["places"])
    answer = int(_frac(k / _PHI) * places)  # a golden-ratio step along the list of places
    far = topo["far"][answer]
    begin = int(far[int(_h01("start", k) * len(far))])
    step = max(1, round(m / _PHI))
    while math.gcd(step, m) != 1:
        step += 1
    parts = np.arange(m)
    slot = np.empty(m)
    slot[(int(_h01("ask", k) * m) + parts * step) % m] = parts  # each part is asked once, far from the part before
    tight = np.zeros(m, dtype=bool)
    tight[topo["tight"][answer]] = True
    flip = np.array([_h01(f"flip{p}", k) < 0.5 for p in range(m)])
    # After the answer the wires forget, the slack ones first and the tight ones last, so gold still points at the ball.
    forget = np.empty(m)
    order = (int(_h01("forget", k) * m) + parts * step) % m
    forget[order[~tight[order]]] = _FORGET[0] + _FORGET[1] * np.arange(m - int(tight.sum()))
    forget[order[tight[order]]] = _FORGET[2] + _FORGET[3] * np.arange(int(tight.sum()))
    if len(topo["problems"]) > 5:
        topo["problems"].clear()
    hit = topo["problems"][k] = {
        "answer": answer, "route": _route(topo, begin, answer) if begin != answer else None,
        "slot": slot, "tight": tight, "sign": np.where(flip, -1.0, 1.0), "lead": np.where(flip, 1.0, 0.0), "forget": forget,
        "flow": np.mod(-topo["walk"][answer] / 21.0, 1.0).astype(np.float32),  # gold dashes run down the wires to the answer
    }  # fmt: skip
    return hit


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Slack or Tight onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    thread = float(np.clip(params.get("thread", DEFAULTS["thread"]), 0.0, 1.0))
    restless = float(np.clip(params.get("restless", DEFAULTS["restless"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))
    topo = _venue(xyz, ctx)
    k = math.floor(tt / _CYCLE_S)
    tau = tt - k * _CYCLE_S  # seconds into this problem, reduced in float64
    prob = _problem(topo, k)
    part, along, m = topo["part"], topo["along"], topo["parts"]
    beat = _ASK_S / m

    # ── The questions: per part, how far the front of its answer has come ────────────────────────
    asked = tau - prob["slot"] * beat  # seconds since each part was asked, negative before
    run = _FRONT_RUN / _TURN_S

    def front(since: np.ndarray) -> np.ndarray:
        """0 before the front reaches an LED, 1 once it has turned."""
        c0 = ((since - _FRONT_AT - _FRONT_RUN * prob["lead"]) / _TURN_S).astype(np.float32)
        x = np.clip(c0[part] - (run * prob["sign"]).astype(np.float32)[part] * along, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    known = front(asked)
    if tau > _FORGET[0]:
        known *= 1.0 - front(tau - prob["forget"])
    taut = known * prob["tight"][part]
    slack = known - taut
    swell = _ss(0.0, 0.6, asked) * (1.0 - _ss(2.8, 4.0, asked))  # the change of unit: the asked part comes into view
    near = (_ss(-2.0 * beat, 0.0, asked) * (1.0 - _ss(1.0, 2.6, asked)) * float(_ss(0.0, 1.5, tau))).astype(np.float32)[part]

    # ── The wires: restless indigo, loose rose or flowing gold, each with its own life along the wire ──
    kick, lift, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))

    def beads(phase: np.ndarray, period_s: float, table: np.ndarray, advance: float) -> np.ndarray:
        x = phase - np.float32(_frac(tt / period_s + advance))
        x += x < 0.0
        return table.take(np.minimum((x * np.float32(_LUT_N)).astype(np.intp), _LUT_N - 1))

    quick = beads(topo["q13"], 1.6, _QUICK, 0.16 * kick + 0.09 * treble) * (np.float32(0.75) + np.float32(0.25) * near)
    # Tight wires answer first. The loose rose strands take up the pull more slowly.
    comet = beads(topo["q34"], 5.5, _COMET, 0.04 * kick + 0.09 * wake + 0.09 * lift)
    dash = beads(prob["flow"], 1.75, _QUICK, 0.15 * kick + 0.06 * treble)
    lively = np.float32(min(1.0, restless / 0.6))
    level = np.float32(0.12) + np.float32(0.12) * lively * quick + np.float32(0.14) * near
    _, mid, high = params.get("_audio", (0.0, 0.0, 0.0))
    level += slack * (np.float32(0.22) + np.float32(0.4 + 0.04 * mid) * lively * comet - level)
    level += taut * (np.float32(0.62) + np.float32(0.38 + 0.025 * high) * dash - level)
    level = np.minimum(level * (np.float32(1.0) + np.float32(_SWELL) * swell.astype(np.float32)[part]), np.float32(1.0))

    drift = np.float32(5.0 * _drift(tt, 233.0, 0.2))  # the whole scheme drifts together
    shade = topo["part_hue"][part]  # each part has its own shade inside its state, a golden-ratio step from the last

    def tone(of: tuple[float, float, float], bead: np.ndarray) -> np.ndarray:
        return np.float32(of[0]) + drift + np.float32(of[1]) * shade + np.float32(of[2]) * bead

    hue = tone(_HUE_ASK, quick)
    hue += slack * (tone(_HUE_SLACK, comet) - hue)
    hue += taut * (tone(_HUE_TIGHT, dash) - hue)
    rgb = _VIVID.take((hue * np.float32(2.0)).astype(np.intp), axis=0) * level[:, None]

    # ── The thread: the walk so far, lit along its whole length ──────────────────────────────────
    route = prob["route"]
    shown = thread * float(_ss(0.0, 1.5, tau) * (1.0 - _ss(_THREAD_END[0], _THREAD_END[1], tau)))
    if route is not None and shown > 0.0:
        leds, at = route
        head = min(_WALK_RATE * tau, float(at[-1]))
        upto = int(np.searchsorted(at, head + 4.0))
        leds, behind = leds[:upto], np.maximum(head - at[:upto], 0.0).astype(np.float32)
        # It cools over its whole length, from a white-hot head through pale lavender and orchid to deep violet
        # at the old end, so the strands of the route show the order of the walk. Dashes march along it to the head.
        age = behind * np.float32(1.0 / max(head, 144.0))
        # A tug at the head rolls back down the thread.
        step = at[:upto] / 55.0 - _frac(tt / 2.6 + 0.12 * kick + 0.1 * lift)
        step += np.float32(0.12 * (kick - wake)) * age
        march = _MARCH.take((np.mod(step, 1.0) * _LUT_N).astype(np.intp) % _LUT_N)
        glow = ((np.float32(0.6) + np.float32(0.4) * march) * (np.float32(1.0) - np.float32(0.35) * age))[:, None]
        pale = (np.float32(0.42) * np.square(np.float32(1.0) - age))[:, None]
        hue = _VIVID.take((np.interp(age, *_THREAD_HUE) * 2.0).astype(np.intp), axis=0)
        line = (hue * (1.0 - pale) + _WHITE_HOT * pale) * glow
        white = np.exp(-np.square(behind / np.float32(21.0 * (1.0 + 0.22 * treble))))[:, None]
        line = np.maximum(line * (1.0 - white), _WHITE_HOT * white)
        cover = (_ss(-3.5, 0.5, (head - at[:upto]).astype(np.float32)) * np.float32(shown))[:, None]
        rgb[leds] = rgb[leds] * (1.0 - cover) + line * cover

    # ── The answer: a ball of white gold opens at the place. Nothing travels to it ───────────────
    # The last answer still glows as an ember while the next walk starts, so the reset is never one flat colour.
    for answer, since in ((_problem(topo, k - 1)["answer"], tau + _CYCLE_S), (prob["answer"], tau)):
        opened = float(_ss(_BALL[0], _BALL[1], since) * (1.0 - _ss(_BALL[2], _BALL[3], since)))
        if opened <= 0.0:
            continue
        leds, d = topo["balls"][answer], topo["ball_d"][answer]
        size = np.float32(0.35 + 0.65 * float(_ss(_BALL[0], _BALL[1], since)))
        cover = (_ss(size, 0.6 * size, d) * np.float32(opened))[:, None]
        core = _ss(0.95 * size, 0.4 * size, d)[:, None]
        rgb[leds] = np.maximum(rgb[leds] * (1.0 - cover), (_GOLD * (1.0 - core) + _WHITE_GOLD * core) * cover)

    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
