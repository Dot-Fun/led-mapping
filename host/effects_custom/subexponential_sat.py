"""Without Searching: the forest stops trying everything and divides itself into rooms.

Source: github.com/openai/math, family 378, "The Exponential Time Hypothesis is False" (2026-10-25), read as
raw research data. It is a machine-written manuscript that nobody outside OpenAI has checked.

What the paper claims, and what it would unlock. Until now everyone built on the belief (the Exponential
Time Hypothesis) that a yes/no puzzle with n choices can only be settled by trying about 2^n combinations
one after another. The paper claims an exact count of all solutions with no such search, in
2^(n / sqrt(log n)) steps. If it holds, brute force is not the limit. Exact counts and fair samples of
solutions, of graph colourings and of perfect matchings come faster than trying everything, and hundreds of
"no faster way exists" results that rest on the hypothesis lose their footing. It does not make NP easy and
it does not break cryptography: the exponent shrinks by sqrt(log n), no more.

How the proof does it, and where that is in the light:

  * The old way. One white light, about ten LEDs long at full drive, crawls along the wires in wiring
    order, LED after LED through the whole venue, and leaves a long thinning trail of where it has been. It never finishes. It is the search
    that tries every combination in turn.
  * The cut into groups. The proof splits the variables into a few small groups and sums each group alone.
    Here the venue divides into 3 or 5 rooms: closed cells of space round seed points, walled on every side,
    some beside each other and some above. Few rooms, so each is a large share of the venue. A room is one
    hue, bright at its heart, and its walls are dark (about an eighth of a heart's drive).
  * Each group does its own small search. Inside a room, swells of light run along every wire. They
    slow and come to rest when the room has its answer. The room flashes once, then glows steady from its
    heart and darkens and turns toward the wall hue at its far edge, and its swells stand still and faint
    where they stopped. Even a room that is mostly one outlying fixture shades along that fixture.
  * Small is fast. The work of a group grows as 2^(its size), which is the whole trick: many small searches
    cost far less than one big one. Rooms differ in size on purpose, and the smallest settles about 0.7 s
    after the cut while the largest takes 6.5 s. The crawler is the one room that holds
    everything.
  * A few shared measurements. Groups may talk only through a few linear measurements. Once a room has
    settled, sparks in the accent run along a few of the wires that leave it and thread its dark walls.
  * Evaluation points. The proof does not solve the puzzle itself. It evaluates a polynomial H(T) at points
    T = 1 ... Q, and every point has its own partition. Every 13 s the seeds glide to a new arrangement, the
    rooms re-form with other sizes, and the work starts again.
  * The answer. H(0), the count, is interpolated from those points and never searched for. After 1 or 2
    evaluation points (every 26 or 39 s) the walls melt and the accent runs along every wire of the venue at once, spreading
    from the heart and passing the crawler. Under it the rooms turn one after another to a single hue, the
    last of them as the epoch ends. Then a new puzzle: new seeds, a new number of rooms, a new palette.

Colour (OKLab hue angles, linear light, the controllers run with gamma off). The proof has independent
parts, one scarce link and one answer, so the scheme is: one arc of hues for the rooms, its true complement
for the link, and the arc's middle for the answer. Each puzzle's arc is 150 degrees wide, and room
hues stand at even steps along it (75 degrees apart for three rooms), dealt two places apart so rooms that
follow each other on the spiral do not get neighbouring hues. The arc's middle turns by the golden angle at every new puzzle, so the
arcs tour the whole wheel and never fall into a pattern, and the rooms rotate to their new hues the short
way round. The link (the sparks and the answer's run) is the complement of the arc's middle, at least 105
degrees from every room, at full drive in the head of a spark only: its tail turns back toward the arc on
the side that avoids yellow and olive. The answer's run keeps the accent of its own puzzle while the next
puzzle's rooms take their hues. Walls take the hue a quarter turn from the arc's middle on its cooler side,
which no room holds, and each room turns toward it at its rim, so rooms show as bright bodies on a near
dark ground of another colour. A dim yellow or orange reads brown on these LEDs, so where a warm hue would run low it is
lifted and turned toward red. The crawler is white, the one thing with no hue of its own. The wheel
is equalised part of the way, so a blue room and a magenta room put about the same light on the venue,
and every epoch is scaled to the same mean light. Palettes change by rotation of hue only.

The golden ratio does the spacing everywhere. Seeds sit on a golden-angle spiral in plan with heights in
golden-ratio sequence, so they fill the volume evenly for 3 or for 5 rooms. Room sizes follow frac(g / phi).
Three rooms come up 0.618 of the time and five the rest. Puzzles are 2 or 3 epochs long in the order of the
Fibonacci word, so the rhythm of answers never settles into a beat. Trains on the wires are Fibonacci
numbers of LEDs apart (34 for the swells, 55 for the answer's run, 89 for the sparks), an epoch is
13 s, and the crawler's lap shares no period with it. The crawler's trail thins by frac(i / phi), which
leaves evenly spaced survivors.

Nothing loops. All structure comes from hashes of the unbounded epoch and puzzle numbers of the wall clock.
Nothing depends on where a viewer stands. Scan confidence data is not used: nothing in this proof
corresponds to it.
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

NAME = "Without Searching"
DESCRIPTION = (
    "From the disproof of the Exponential Time Hypothesis. One cold light crawls the wires trying everything in turn. "
    "Round it the venue divides into glowing rooms that each work alone, small rooms settling first, and trade sparks "
    "in the complement of their colours through their walls. Then the walls melt and that colour runs down every wire at once."
)
DEFAULTS = {
    "speed": 1.0,
    "sparks": 0.7,
    "crawler": 1.0,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_GOLD = _PHI - 1.0  # frac(k * _GOLD) is the golden-ratio sequence
_GOLDEN_ANGLE = 2.0 * math.pi * (1.0 - _GOLD)
# Studio clears ctx.state whenever a controller drops or returns, so the venue cache lives here.
_LIVE: dict[str, Any] = {}

_EPOCH_S = 13.0  # one evaluation point, in seconds
# Inside an epoch, times below run on a clock of 21 beats per epoch, 21 / 13 beats a second.
_PACE = 21.0 / _EPOCH_S
_GLIDE_S = 8.0  # the seeds take this many beats to reach a new arrangement
_BACK_S = 4.0  # the last room goes back to work this many beats into an epoch
_T_BIG = 10.5  # the largest room settles this many beats after the glide
_T_SMALL = 1.2  # no room settles sooner than this
_ROOMS_MAX = 5
_BEAD_LEDS, _BEAD_V = 34.0, 7.0 / _PACE  # swells of a room's own search: spacing along the wire, and LEDs per beat (7 a second)
_SPARK_LEDS, _SPARK_V = 89.0, 7.0  # accent sparks between settled rooms
_RUN_LEDS, _RUN_V = 55.0, 7.0  # the accent that runs every wire at the answer
_CRAWL_V = 5.0  # LEDs per second of the old way
_TRAIL_LEDS = 89.0  # the crawler's trail thins to 1/e over this many LEDs

_FLOOR = 0.11  # level inside a wall, about an eighth of a room's heart, so a seam stays lit on a dimmed rig. Nothing goes darker.
_WALL_LEDS = 28.0  # a wall is this many LED spacings deep on each side, so a gliding wall steps softly at 28 fps
_LIGHT = 0.16  # mean drive of the venue when every room has settled, over the three channels
_LEAN = 15.0  # degrees of hue between a room and the crest of its swells
_STRETCH = 0.5  # how far the room cut evens out the venue's proportions: 0 true metres, 1 a cube
_SPREAD = 0.5  # seeds lie half way between where the LEDs are dense and an even spread over the venue's box
_SPAN = 150.0  # the arc of one puzzle's room hues: three rooms stand 75 degrees apart, five 37.5
_RIM = 0.7  # share of the way a room's hue turns toward its puzzle's wall hue at the room's rim
_SILVER = np.array([0.72, 0.86, 1.0], dtype=np.float32)

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """2,880 colours at even steps of OKLab hue, as linear RGB: the most saturated light an LED makes at each hue.

    Hues lighter than `lightness` are driven lower, so cyan does not outshine blue and violet.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(2880) / 8.0
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.86)
# Blue gives a third of the light of magenta at the same drive. Lift the dim hues part of the way, so a blue
# room and a magenta room put about the same light on the venue.
_VIVID = (_VIVID * ((0.5 / _VIVID.mean(axis=1)) ** 0.6)[:, None]).astype(np.float32)
_PURE = (_VIVID / _VIVID.max(axis=1, keepdims=True)).astype(np.float32)  # each hue at full drive, for the accents


def _wrap(d: Any) -> Any:
    """A hue difference in degrees, taken the short way round the wheel."""
    return (d + 180.0) % 360.0 - 180.0


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _comet(spacing: float) -> np.ndarray:
    """One spark of a train over one spacing of wire (1,024 steps): its cover, its tail and its white core.

    The head rises over 7 LEDs and holds the accent at full drive with a white core for 4. The tail leaves
    the accent at once and turns back toward the rooms' arc as it fades over 10 LEDs, so the accent is never
    seen at part strength (a dim yellow or orange reads as brown on these LEDs).
    """
    q = (np.arange(1024) + 0.5) / 1024.0 * spacing  # LEDs along the wire. The train moves toward larger q.
    head = spacing - 8.0
    cover = _ss(head + 7.0, head, q) * _ss(head - 14.0, head - 4.0, q)
    tail = np.clip((head - 4.0 - q) / 10.0, 0.0, 1.0)
    core = np.exp(-np.square((q - head + 1.5) / 1.5))
    return np.stack([cover, tail, core]).astype(np.float32)


_SPARK = _comet(_SPARK_LEDS)
_RUN = _comet(_RUN_LEDS)


def _paint(shape: np.ndarray, q: np.ndarray, design: dict[str, Any], gate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Colour and cover of the sparks at steps q of a comet, in the accent of a design."""
    cover, tail, core = shape[0].take(q) * gate, shape[1].take(q), shape[2].take(q)[:, None]
    hue = np.float32(design["accent"]) + np.float32(design["fade"]) * tail
    colour = np.minimum(_VIVID.take((hue * np.float32(8.0)).astype(np.intp) % 2880, axis=0) * np.float32(design["peak"]), np.float32(1.0))
    colour = colour * (np.float32(1.0) - np.float32(0.5) * core) + np.float32(0.5) * core
    return colour * cover[:, None], cover


_X = (np.arange(1024) + 0.5) / 1024.0
_SWELL = np.where(np.abs(_X - 0.5) < 0.19, 0.5 + 0.5 * np.cos(np.pi * (_X - 0.5) / 0.19), 0.0).astype(np.float32)


def _h01(tag: str, k: int) -> float:
    """Hash of an epoch or puzzle number to [0, 1). The number is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _puzzle(k: int) -> tuple[int, int, int]:
    """Puzzle number of epoch k, the epoch's place in it, and the puzzle's length in epochs.

    Puzzle n starts at epoch 2 n + floor(n / phi), so lengths are 2 or 3 in the order of the Fibonacci word.
    """

    def start(n: int) -> int:
        return 2 * n + math.floor(n * _GOLD)

    n = math.floor(k / (2.0 + _GOLD))
    while start(n + 1) <= k:
        n += 1
    while start(n) > k:
        n -= 1
    return n, k - start(n), start(n + 1) - start(n)


def _count(n: int) -> int:
    """Rooms of puzzle n: 3 or 5, both Fibonacci numbers. Few rooms, so each is a large share of the venue."""
    return 3 if _h01("rooms", n) < _GOLD else 5


def _build_venue(pts: np.ndarray, led_idx: np.ndarray, ctrl: np.ndarray, key: tuple) -> dict[str, Any]:
    n = len(pts)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))

    # The body of the venue: its middle 70 percent along each axis. Seeds are laid out over it.
    lo, hi = np.percentile(pts, 15.0, axis=0), np.percentile(pts, 85.0, axis=0)
    heart = np.median(pts[np.all((pts >= lo) & (pts <= hi), axis=1)], axis=0) if n > 8 else np.median(pts, axis=0)
    half = np.maximum(0.5 * (hi - lo), 3.0 * pitch)
    # The rooms are cut in a space where the body is nearer a cube: each axis is scaled half of the way to
    # the mean extent. In true metres a wide low venue gets only upright walls, and its rooms stand side by
    # side like columns. This way some rooms also lie above others.
    cut = pts * (np.clip((np.prod(half) ** (1.0 / 3.0) / half) ** _STRETCH, 0.5, 2.0)).astype(np.float32)
    away = np.linalg.norm(pts - heart, axis=1)
    reach = max(float(np.percentile(away, 90.0)), 1e-6)

    # The wire: LEDs in wiring order, controller after controller. Each controller's wire gets its own
    # offset, so trains on two controllers are out of step.
    order = np.lexsort((led_idx, ctrl))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    wire = led_idx.astype(np.float64) + 1000.0 * np.modf(ctrl * _GOLD)[0]
    lane = np.floor(wire / _SPARK_LEDS)
    return {
        "key": key,
        "ref": None,
        "tree": tree,
        "pts": pts,
        "cut": cut,
        "sq": np.einsum("ij,ij->i", cut, cut)[:, None],
        "pitch": pitch,
        "sorted": np.sort(pts.astype(np.float64), axis=0).T,
        "quantile": np.linspace(0.0, 1.0, n),
        "lo": np.percentile(pts, 2.0, axis=0).astype(np.float64),
        "hi": np.percentile(pts, 98.0, axis=0).astype(np.float64),
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0))[:, None],
        # An accent over a room's hue on a dense cluster blurs to grey at a distance, so the accents stay off it.
        "open": _ss(0.45, 0.9, np.clip(1.0 / excess, 0.15, 1.0)).astype(np.float32),
        "away": np.minimum(away / reach, 1.3).astype(np.float32),  # distance from the heart, 1 at the 90th percentile
        "whole": (0.12 + 0.7 * np.exp(-np.square(away / (0.6 * reach)))).astype(np.float32),  # level of the venue as one room
        "order": order,
        "thin": np.maximum(np.modf(rank * _GOLD)[0], 0.03).astype(np.float32),  # when a trail LED goes out
        "bead": np.modf(wire / _BEAD_LEDS)[0].astype(np.float32),
        # Swells that stand still in the one room of the answer. They belong to no room and no puzzle, so the
        # venue keeps them across the hand-over from one puzzle to the next.
        "still": np.float32(0.6) * _SWELL.take((np.modf(wire / _BEAD_LEDS)[0] * 1023.0).astype(np.intp)),
        "spark": np.modf(wire / _SPARK_LEDS)[0].astype(np.float32),
        "run": wire / _RUN_LEDS,
        "lane": np.modf(np.abs(np.sin(lane * 12.9898 + 4.1)) * 43758.5453)[0].astype(np.float32),  # which wires carry sparks
        "designs": {},
        "static": None,
    }


def _rooms(venue: dict[str, Any], n: int, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeds and sizes of the rooms at evaluation point j of puzzle n."""
    r = _count(n)
    g = np.arange(r)
    # A golden-angle spiral in plan that turns a third of a golden angle at every evaluation point, with
    # heights and sizes in golden-ratio sequence. Sizes reshuffle, so another room is the small one each time.
    turn = 2.0 * math.pi * _h01("spin", n) + j * _GOLDEN_ANGLE / 3.0 * (1.0 if _h01("way", n) < 0.5 else -1.0)
    rho = 0.46 * np.sqrt((g + 0.5) / r)
    ang = g * _GOLDEN_ANGLE + turn
    lift = 0.06 + 0.88 * np.modf(g * _GOLD + _h01("lift", n) + j * _GOLD**2)[0]
    # Laid out in rank along each axis, the seeds go where the LEDs are, and every outlying fixture falls into
    # one room. Laid out evenly over the venue's box, they leave the main body as one room. Half way between,
    # most rooms divide the main body and the outlying fixtures are divided too.
    at = np.stack([0.5 + rho * np.cos(ang), lift, 0.5 + rho * np.sin(ang)], axis=1)
    sorted_axes = venue["sorted"]
    seeds = np.stack([np.interp(at[:, c], venue["quantile"], sorted_axes[c]) for c in range(3)], axis=1)
    seeds += _SPREAD * (venue["lo"] + at * (venue["hi"] - venue["lo"]) - seeds)
    seeds = venue["cut"][venue["tree"].query(seeds)[1]]  # a seed sits on a real LED, so a room has a bright heart
    apart = np.linalg.norm(seeds[:, None] - seeds[None], axis=2) + 1e9 * np.eye(r)
    size = 2.0 * np.modf((g + 0.5) * _GOLD + _h01("size", n) + j * _GOLD)[0] - 1.0
    grow = np.zeros(_ROOMS_MAX, dtype=np.float32)
    grow[:r] = 0.3 * float(np.median(apart.min(axis=1))) * size  # added to a room's reach: a large value makes a large room
    out = np.full((_ROOMS_MAX, 3), 1e6, dtype=np.float32)  # unused rooms lie far away
    out[:r] = seeds
    return out, grow


def _nearest(venue: dict[str, Any], seeds: np.ndarray, grow: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Room of each LED, distance to that room's seed, how much nearer its own room is than the next one, and that next room."""
    d = np.sqrt(np.maximum(venue["sq"] + np.einsum("ij,ij->i", seeds, seeds) - 2.0 * (venue["cut"] @ seeds.T), 0.0))
    reach = d - grow
    room = np.argmin(reach, axis=1)
    rows = np.arange(len(room))
    own = reach[rows, room]
    to_seed = d[rows, room]
    reach[rows, room] = np.inf
    other = np.argmin(reach, axis=1)
    return room, to_seed, reach[rows, other] - own, other


def _glow(venue: dict[str, Any], room: np.ndarray, to_seed: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """1 at a room's heart, falling over the room's own reach, so a fixture that lies far out in a room (the
    stairs, the cone tree) still shades along its length."""
    # The reach is the root mean square distance, each LED weighted by how deep it lies inside its room. An
    # LED that a gliding wall hands from room to room has no weight at that moment, so the reach never jumps.
    w = inside.astype(np.float64) + 1e-6
    rms = np.sqrt(np.bincount(room, w * to_seed * to_seed, minlength=_ROOMS_MAX) / np.maximum(np.bincount(room, w, minlength=_ROOMS_MAX), 1e-6))
    width = np.maximum(1.5 * rms, 4.0 * venue["pitch"]).astype(np.float32)
    return np.exp(-np.square(to_seed / width.take(room))).astype(np.float32)


def _centre(n: int) -> float:
    """Middle hue of puzzle n's arc. Each puzzle turns it by the golden angle, so arcs never repeat a pattern."""
    return 360.0 * math.fmod(n * (1.0 - _GOLD), 1.0)


def _design(venue: dict[str, Any], k: int) -> dict[str, Any]:
    """Everything fixed for epoch k: its puzzle, its rooms, their hues and how long each room works."""
    n, j, length = _puzzle(k)
    answer = j == length - 1
    seeds, grow = _rooms(venue, n, j - 1 if answer else j)  # at the answer the rooms stay where they were
    r = _count(n)
    room, to_seed, margin, _ = _nearest(venue, seeds, grow)
    share = np.bincount(room, minlength=_ROOMS_MAX).astype(np.float64)
    # Work grows as 2^size. A room a quarter of the size of the largest settles eight times sooner.
    work = np.maximum(_T_SMALL, _T_BIG * 2.0 ** (-4.0 * (1.0 - share / max(1.0, share.max()))))

    # Room hues stand evenly along an arc of 150 degrees round its middle, so a puzzle is one family of colours
    # and never holds two opposite hues. Hues are dealt two places apart, so rooms that follow each other on
    # the spiral never get neighbouring hues.
    g = np.arange(_ROOMS_MAX)
    centre = _centre(n)
    lo = centre - 0.5 * _SPAN
    slot = (2 * g + int(r * _h01("deal", n))) % r
    hue = lo + _SPAN / (r - 1) * slot
    # The link is the arc's true complement, 105 degrees or more from every room. Its tail turns back toward
    # the arc on the side that keeps it out of yellow and olive, which read as brown at part strength.
    accent = centre + 180.0
    def olive(f: float) -> float:
        return float(np.mean(np.abs(_wrap(accent + f * np.linspace(0.3, 1.0, 8) - 100.0)) < 40.0))

    fade = 110.0 if olive(110.0) <= olive(-110.0) else -110.0
    # Walls take the hue a quarter turn from the arc's middle on its cooler side: no room holds it, so walls
    # show as a seam of another colour, and a cool seam stays clean where it is dim.
    wall = min((centre + 90.0, centre - 90.0), key=lambda w: abs(_wrap(w - 265.0)))
    # Hues differ in how much light they give, and room shapes differ. Scale each epoch so the venue gets
    # the same light whatever the palette and the cut, or it would dim and brighten as puzzles pass.
    weight = venue["gain255"][:, 0] / venue["gain255"].sum()
    inside = _ss(0.0, _WALL_LEDS * venue["pitch"], margin)
    light = _VIVID.mean(axis=1)[(hue[room] * 8.0).astype(np.intp) % 2880]
    settled = float(weight @ ((_FLOOR + (0.318 + 0.9 * _glow(venue, room, to_seed, inside) - _FLOOR) * inside) * light))
    working = float(weight @ ((_FLOOR + (0.364 - _FLOOR) * inside) * light))  # 0.364 is the mean level of a wire with running swells
    shown = centre if answer else _centre(n - 1)
    stagger = np.modf(g * _GOLD + _h01("turn", k))[0]  # rooms go back to work one after another
    if answer or j == 0:
        # At the answer the room nearest the shared hue turns first and the farthest holds out to the end.
        # Out of the answer the farthest leaves first. So the venue is one hue for a moment only.
        far = np.argsort(np.argsort(np.abs(_wrap(hue[:r] - shown))))
        stagger[:r] = (far if answer else r - 1 - far) / (r - 1)
    # A room's swells travel a whole number of spacings in an epoch, so they stand at the same place when the
    # room rests and the next epoch takes them up without a jump. At the answer they do not move.
    total = _GLIDE_S - _BACK_S * stagger + work / 3.0
    rate = (0.0 if answer else 1.0) * np.maximum(1.0, np.rint(total * _BEAD_V / _BEAD_LEDS)) / total
    return {
        "first": j == 0,
        "answer": answer,
        "seeds": seeds,
        "grow": grow,
        "work": work.astype(np.float32),
        "hue": hue.astype(np.float32),
        "lean": np.where(hue <= centre, _LEAN, -_LEAN).astype(np.float32),  # a swell leans toward the middle of the palette
        "scale": float(np.clip(_LIGHT / settled, 0.7, 1.6)),
        "lift": float(np.clip(settled / working, 0.9, 2.5)),  # a working room is raised to the light of a settled one
        "whole_scale": float(np.clip(_LIGHT / float(weight @ venue["whole"] * _VIVID[int(shown * 8.0) % 2880].mean()), 0.4, 1.6)),
        "mid": centre,  # the hue of this puzzle's answer
        "before": _centre(n - 1),  # the hue of the answer before it
        "accent": accent,
        "fade": fade,
        "peak": 1.0 / float(_VIVID[int(accent % 360.0 * 8.0)].max()),  # drive that brings the accent's head to full
        "wall": wall,
        "stagger": stagger.astype(np.float32),
        "rate": rate.astype(np.float32),  # spacings per second of a room's swells at full speed
        "offset": np.modf(g * _GOLD**2 + _h01("beads", n))[0].astype(np.float32),
        "live": r,
    }


def _overlay(rgb: np.ndarray, idx: Any, colour: np.ndarray, cover: np.ndarray) -> None:
    """Lay an accent over the scene: max, never a mix, so the accent and white do not turn grey."""
    rgb[idx] = np.maximum(rgb[idx] * (np.float32(1.0) - cover)[:, None], colour)


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Without Searching onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    sparks = float(np.clip(params.get("sparks", DEFAULTS["sparks"]), 0.0, 1.5))
    crawler = float(np.clip(params.get("crawler", DEFAULTS["crawler"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))

    venue = _LIVE.get("venue")
    if venue is None or venue["ref"] is not xyz:  # the engine passes one array per scene, so hashing every frame is waste
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        led_idx = np.asarray(getattr(ctx, "led_indices", ()), dtype=np.int64)
        names = list(getattr(ctx, "controller_ids", ()) or ())
        if len(led_idx) != n or len(names) != n:  # no wiring known: the LED order is the wire
            led_idx, names = np.arange(n, dtype=np.int64), [""] * n
        seen = {c: i for i, c in enumerate(sorted(set(names), key=str))}  # by name, so the LED order does not matter
        ctrl = np.array([seen[c] for c in names], dtype=np.int64)
        key = tuple(hashlib.blake2b(a.tobytes(), digest_size=8).digest() for a in (pts, led_idx, ctrl))
        if venue is None or venue["key"] != key:
            venue = _LIVE["venue"] = _build_venue(pts, led_idx, ctrl, key)
        venue["ref"] = xyz

    k = math.floor(tt / _EPOCH_S)
    tau = (tt - k * _EPOCH_S) * _PACE  # beats into the epoch, exact in float64
    designs = venue["designs"]
    for i in (k - 1, k):
        if i not in designs:
            designs[i] = _design(venue, i)
    for i in [i for i in designs if i < k - 1 or i > k]:
        del designs[i]
    cur, prev = designs[k], designs[k - 1]

    # ── The rooms: which room each LED is in, and how deep inside it ────────────────────────────
    gliding = tau < _GLIDE_S and not (cur["first"] or cur["answer"])
    if gliding:
        e = float(_ss(0.0, _GLIDE_S, tau))
        room, to_seed, margin, other = _nearest(venue, prev["seeds"] + (cur["seeds"] - prev["seeds"]) * np.float32(e), prev["grow"] + (cur["grow"] - prev["grow"]) * np.float32(e))
        scale = prev["scale"] + (cur["scale"] - prev["scale"]) * e
        lift = prev["lift"] + (cur["lift"] - prev["lift"]) * e
        inside = _ss(0.0, _WALL_LEDS * venue["pitch"], margin)
        glow = _glow(venue, room, to_seed, inside)
        near_wall = np.flatnonzero(margin < 11.0 * venue["pitch"])
        links = {"links": near_wall, "other": other[near_wall], "edge": np.float32(1.0) - _ss(3.0 * venue["pitch"], 11.0 * venue["pitch"], margin[near_wall])}
    else:
        static = venue["static"]
        if static is None or static["k"] != k:
            room, to_seed, margin, other = _nearest(venue, cur["seeds"], cur["grow"])
            near_wall = np.flatnonzero(margin < 11.0 * venue["pitch"])
            inside = _ss(0.0, _WALL_LEDS * venue["pitch"], margin)  # 0 in a wall, 1 inside a room
            static = venue["static"] = {
                "k": k,
                "room": room,
                "inside": inside,
                "glow": _glow(venue, room, to_seed, inside),  # 1 at the room's heart
                "links": near_wall,
                "other": other[near_wall],  # the room on the far side of the wall
                "edge": (np.float32(1.0) - _ss(3.0 * venue["pitch"], 11.0 * venue["pitch"], margin[near_wall])).astype(np.float32),
            }
        room, inside, glow, links = static["room"], static["inside"], static["glow"], static
        scale, lift = cur["scale"], cur["lift"]
    answer, first = cur["answer"], cur["first"]

    # ── Per room: its hue, how far its search has come, whether it has settled ──────────────────
    if answer:  # rooms turn one after another to the hue of the answer, the last of them as the epoch ends
        hue_room = cur["hue"] + (np.float32(cur["mid"]) - cur["hue"]) * _ss(0.0, 7.0, np.float32(tau) - 13.0 * cur["stagger"])
        melt = float(_ss(1.5, 15.0, tau))
        flood = float(_ss(2.0, 9.0, tau))
    elif first:  # and out of the last answer into their own hues, as the walls of the new puzzle form
        hue_room = np.float32(cur["before"]) + _wrap(cur["hue"] - np.float32(cur["before"])) * _ss(0.0, 5.0, np.float32(tau) - 3.0 * cur["stagger"])
        melt = 1.0 - float(_ss(0.5, 7.0, tau))
        flood = 1.0 - float(_ss(1.0, 6.5, tau))
    else:
        hue_room, melt = cur["hue"], 0.0
    done = np.clip((np.float32(tau) - np.float32(_GLIDE_S)) / cur["work"], 0.0, 1.0)  # 0 while the seeds glide, 1 when settled
    # Every room had settled when the last epoch ended. They go back to work one after another: the swells
    # start, run at full speed while the seeds glide, and coast to rest as the room settles.
    back = np.float32(_BACK_S) * cur["stagger"]
    travelled = np.clip(np.float32(tau), back, np.float32(_GLIDE_S)) - back + cur["work"] * (np.float32(1.0) - (np.float32(1.0) - done) ** 3) * np.float32(1.0 / 3.0)
    phase = cur["offset"] + travelled * cur["rate"]
    kick, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    phase += np.float32(0.12 * wake + 0.07 * swell + 0.035 * treble)
    since = np.float32(tau - _GLIDE_S) - cur["work"]
    settled = _ss(-1.5, 0.0, since)  # a room comes to rest over 1.5 beats, about a second
    if answer:
        settled = np.ones_like(settled)
    elif tau < _BACK_S + 2.6:
        settled = np.maximum(settled, np.float32(1.0) - _ss(0.0, 2.5, np.float32(tau) - back))
    swell_room = np.float32(0.25 * (1.0 - float(_ss(19.0, 20.8, tau)))) * _ss(-0.6, 0.0, since) * np.exp(np.maximum(since, 0.0) * np.float32(-1.0 / 1.2))

    # ── Light of the rooms ──────────────────────────────────────────────────────────────────────
    sett = settled.take(room)
    # The swell starts at each seed and reaches its own walls a little later.
    offset = phase.take(room) + np.float32(0.12 * (kick - wake)) * glow
    bead = _SWELL.take(((venue["bead"] - offset) % np.float32(1.0) * np.float32(1023.0)).astype(np.intp)) * (np.float32(1.0) - np.float32(0.4) * sett)
    bass, _, high = params.get("_audio", (0.0, 0.0, 0.0))
    level = (np.float32(0.25) + np.float32(0.6 + 0.035 * high) * bead) * (np.float32(lift) + np.float32(1.0 - lift) * sett) + sett * (np.float32(0.9 + 0.06 * bass) * glow)
    level *= np.float32(1.0) + swell_room.take(room)  # a room swells once as it settles
    level = np.float32(_FLOOR) + (level * np.float32(scale) - np.float32(_FLOOR)) * inside
    hue = hue_room.take(room) + cur["lean"].take(room) * (bead * np.float32(1.0 - melt) * inside)  # a swell is a mark of a second hue on the wire
    if melt > 0.0:  # the walls melt, and the venue is one room round its heart
        # The accent of the answer adds light of its own, so the venue under it runs a little lower.
        # Standing swells mark every wire of the one room, so no fixture is a flat colour.
        still = venue["still"]
        whole = venue["whole"] * np.float32(cur["whole_scale"] * (1.0 - 0.18 * flood)) * (np.float32(0.9) + np.float32(0.9) * still)
        level += (whole - level) * np.float32(melt)
        hue += np.float32(0.5 * _LEAN * melt) * still
        hue += np.float32(40.0 * melt) * (venue["away"] - np.float32(0.55))  # one room, shaded from heart to rim
    # Each room turns a little toward the wall hue at its rim, and inside a wall both rooms reach it exactly,
    # so an LED that a gliding wall hands from one room to the next does not change colour.
    toward = np.float32(1.0) - (np.float32(1.0) - np.float32(0.7 * _RIM) * (np.float32(1.0) - glow)) * inside
    # The turn is measured from the room's own hue, which lies within 159 degrees of the wall hue, so it never
    # flips direction while a room rotates to its new hue.
    hue += _wrap(np.float32(cur["wall"]) - cur["hue"]).take(room) * (np.float32(1.0 - melt) * toward)
    # A dim yellow or orange reads brown on these LEDs. Where a warm hue would run low, it is lifted part of
    # the way and turned toward red instead, so warm rooms get their depth from hue, not from dimming.
    warm = np.clip(np.float32(1.0) - np.abs(_wrap(hue - np.float32(95.0))) * np.float32(1.0 / 55.0), 0.0, 1.0) * np.clip(np.float32(1.0) - level * np.float32(1.0 / 0.8), 0.0, 1.0)
    hue += _wrap(np.float32(25.0) - hue) * (np.float32(0.8) * warm)
    level += (np.float32(0.8) - level) * (np.float32(0.5) * warm)
    # A room that has just settled flashes paler for a moment.
    pale = np.float32(0.6) * swell_room.take(room) * inside
    rgb = _VIVID.take((hue * np.float32(8.0)).astype(np.intp) % 2880, axis=0) * (level * (np.float32(1.0) - pale))[:, None] + (np.float32(0.5) * level * pale)[:, None]

    # ── The link: accent sparks on a few wires through the walls of settled rooms ───────────────
    # A room trades sparks from the moment it settles until it goes back to work in the next epoch, and a
    # wall carries them while the room on either side does. So a wall that glides over an LED changes nothing.
    if sparks > 0.0 and (tau < 2.0 or not answer):
        if answer:  # the sparks of the last evaluation point go out as the walls start to melt
            gate = np.full(_ROOMS_MAX, 1.0 - float(_ss(0.0, 2.0, tau)), dtype=np.float32)
        else:
            gate = _ss(0.0, 1.0, since)
            if not first and tau < _BACK_S + 2.6:
                gate = np.maximum(gate, np.float32(1.0) - _ss(0.0, 2.5, np.float32(tau) - back))
            gate = gate * np.float32(1.0 - melt)
        idx = links["links"]
        gate = np.maximum(gate.take(room[idx]), gate.take(links["other"]))
        on = np.flatnonzero((gate > 0.01) & (venue["lane"][idx] < 0.8 * sparks))
        if len(on):
            idx = idx[on]
            spark = math.fmod(tt * _SPARK_V / _SPARK_LEDS, 1.0) + 0.04 * treble
            q = ((venue["spark"][idx] - np.float32(spark)) % np.float32(1.0) * np.float32(1023.0)).astype(np.intp)
            _overlay(rgb, idx, *_paint(_SPARK, q, cur, gate[on] * links["edge"][on] * venue["open"][idx]))

    # ── The answer: the accent runs every wire at once, spreading from the heart ────────────────
    # It runs on, in the answer's accent, while the rooms of the next puzzle take their hues, so the venue is
    # never one flat colour.
    if (answer and tau > 2.0) or (first and tau < 6.5):
        if answer:
            gate = _ss(0.0, 1.2, np.float32(tau - 2.0) - np.float32(6.0) * venue["away"])
        else:
            gate = np.ones(n, dtype=np.float32)
        idx = np.flatnonzero(gate > 0.01)
        if len(idx):
            # The long trains cover many LEDs per turn, so let their momentum carry the beat.
            along = venue["run"][idx] - (math.fmod(tt * _RUN_V / _RUN_LEDS, 1024.0) + 0.008 * kick + 0.018 * wake + 0.01 * treble)
            train = np.floor(along)
            q = ((along - train) * 1023.0).astype(np.intp)
            cover = gate[idx] * venue["open"][idx]
            if first:  # the trains leave one after another, each at full strength: an accent at part strength is chalk
                cover = _ss(0.0, 0.3, flood - 0.7 * np.modf(train % 1024.0 * (377.0 / 1024.0))[0]).astype(np.float32) * venue["open"][idx]
            _overlay(rgb, idx, *_paint(_RUN, q, cur if answer else prev, cover))

    # ── The old way: one cold light in wiring order, and the thinning trail of where it has been ──
    if crawler > 0.0:
        head = math.fmod(tt * _CRAWL_V, float(n))  # reduced in float64
        span = int(min(n, 5.0 * _TRAIL_LEDS * crawler + 4.0))
        back = np.arange(-2, span - 2)  # LEDs behind the head. Two lie ahead of it, where it fades in.
        idx = venue["order"].take(int(head) - back, mode="wrap")
        behind = (back + np.float32(head - int(head))).astype(np.float32)
        trail = np.clip((np.exp(behind * np.float32(-1.0 / (_TRAIL_LEDS * crawler))) / venue["thin"][idx] - np.float32(1.0)) * np.float32(4.0), 0.0, 1.0)
        # The head is about ten LEDs of white at full drive. It fades in over the two LEDs ahead of it.
        cover = (np.clip(0.5 * behind + 1.0, 0.0, 1.0) * (1.0 - _ss(6.0, 11.0, behind))).astype(np.float32)
        _overlay(rgb, idx, np.ones(3, dtype=np.float32) * (cover * np.float32(min(1.0, crawler)))[:, None], cover * np.float32(min(1.0, crawler)))
        # Behind the head the white is added to the light it passed over, so the trail is a pale tint of each
        # room, brighter than the room and never grey. It thins and fades together, so no fixture turns pale.
        fade = np.exp(behind * np.float32(-1.0 / (1.5 * _TRAIL_LEDS * crawler)))
        rgb[idx] += _SILVER * (np.float32(0.4 * min(1.0, crawler)) * trail * fade * (np.float32(1.0) - cover) * (behind > 0.0))[:, None]

    # ── Dense-cluster damping and a clean dark floor ────────────────────────────────────────────
    out = np.minimum(rgb * venue["gain255"], np.float32(255.0))
    # Every LED keeps a low glow: its brightest channel never falls below 7, even in a wall on a dense cluster.
    out *= np.maximum(np.float32(1.0), np.float32(7.0) / np.maximum(out.max(axis=1, keepdims=True), np.float32(1e-3)))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
