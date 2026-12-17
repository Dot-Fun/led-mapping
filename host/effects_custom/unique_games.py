"""The Optimal Cut: a four-coloured jewel that turns about the heart of the venue.

Source: github.com/openai/math, family 102, "The Unique Games Theorem" (2026-09-23), a machine-written
manuscript that nobody outside OpenAI has checked. It claims the Unique Games Conjecture: for every eps and
delta, telling a system of translation constraints a(v) = a(u) + c over K = F_2^s that is 1 - eps
satisfiable from one that is at most delta satisfiable is NP-hard.

What that unlocks, if it holds and P is not NP. For a whole family of hard problems (cut a network in two,
cover it, schedule, cluster) one simple method was known: place every item on a sphere, then cut the sphere
at random (Goemans and Williamson). For Max-Cut it reaches 0.878 of the optimum. The best proof of
impossibility stopped at 0.941, and nobody knew what lay between. With the conjecture proved the gap closes:
the random cut of the sphere is the best that any efficient method can do, for every problem of this kind
(Khot, Kindler, Mossel, O'Donnell, and Raghavendra). The unlock is a limit that is now exact.

What each part of the picture is:

  * The cut. Every LED is a point on a sphere round the heart of the strand forest. Four directions, the
    corners of a tetrahedron, each claim the points nearest them. That is the rounding step the theorem
    says cannot be beaten. In space it gives four solid cones of colour that meet at the heart, and six flat
    walls between them. The whole form turns as one rigid body, about an axis that itself wanders.
  * The walls. A wall is where the rounding is least sure, and it is the cut itself, so it is the brightest
    part: a thin line of pearl, with the two colours at full drive each side of it. The colours stay
    saturated right up to the line. All six walls meet at the heart, in a knot of pearl a few LEDs wide.
  * Certainty. An LED on the axis of a cone is as far from every wall as it can be: the rounding is sure
    of it. So each cone is deep colour, with a second, softer light along its axis.
  * The alphabet. The four colours are K = F_2^2. A translation of K is a half-turn of the tetrahedron
    about one of its three axes: the form lands on itself with every colour traded for its partner.
    About half of the swings are such half-turns.
  * The world before. When the question changes, the form swings to a new pose, and every wall widens
    until the four colours run into each other as one smooth field. This is the relaxation, the easy half
    of the method: every LED holds a direction on the sphere and no label yet. The pearl goes out.
  * The unlock. When the form settles, the field hardens into four colours from the heart outward. A shell
    of full light leaves the heart, and behind it the walls stand bright and wide, then thin to their
    resting width.
  * Every body is cut. A fixture that stands apart from the forest (a tree, a stair run, a tent) would
    lie inside one cone and show one colour. So each such fixture is cut about its own middle, by the same
    four directions at the same moment: the one optimal cut, applied to every separate body.

Colour (OKLCh, linear light, because the controllers run with gamma off):

  * A rectangle tetrad: hues at h, h + 68.75, h + 180 and h + 248.75 degrees. The sides of the rectangle
    stand in the golden ratio. The symmetry group of a rectangle is the Klein four-group, which is F_2^2,
    so each translation of the alphabet is a symmetry of the palette: one trades complements and two
    are reflections.
  * The four labels are equal members of a group, so light hues are driven lower to one OKLab lightness.
  * The palette changes only by rotation of h. A rotation keeps every relation between the labels.
  * A blend is the weighted mean of the label hues, taken as numbers along one arc of the wheel. Such a
    mean cannot cancel, so no blend passes through grey, and the wide walls of the world before are an
    ordered run of hues.
  * Inside its cone a colour leans along the wheel toward the two neighbours that share a side of the
    rectangle, more the nearer their wall, and by about 15 degrees at most. So a cone is a run of near hues and
    not one flat paint, and it stays one colour family: four cones never show a fifth colour. Toward its
    complement a colour does not lean. That wall is the widest step of hue, and the pearl line covers it.
  * Pearl is the only accent, and it is always a wall.

The golden ratio: the sides of the hue rectangle, the turning periods (55 s, 55 phi s and 55 phi^2 s),
and the slot length of the swings (29 phi s). No two of these ever realign.

Nothing loops. Time is the wall clock (`_scene_extras.show_time`). Poses come from hashes of unbounded slot
numbers, so two evenings show different arrangements, and no state restarts. The mode knows no viewpoint:
the form is a function of direction from a point, and it passes through every orientation.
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

NAME = "The Optimal Cut"
DESCRIPTION = (
    "The Unique Games Theorem in light. One four-coloured jewel fills the venue and turns about its heart, "
    "with a wall of pearl light between each two colours. When it swings to a new pose the walls blur into "
    "doubt. When it settles, a shell of light leaves the heart and the walls stand sharp again: the best "
    "possible cut, and proved to be so."
)
DEFAULTS = {
    "speed": 1.0,
    "doubt": 0.6,
    "depth": 0.6,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_TWO_PI = 2.0 * math.pi
# The venue cache lives here, not in ctx.state: Studio clears ctx.state whenever a controller drops or returns.
_LIVE: dict[str, Any] = {}

_TURN_S = 55.0  # one turn of the slow tumble. Its axis wanders with period _TURN_S * phi
_SLOT_S = 29.0 * _PHI  # one question: at most one swing in each slot
_SWING_S = (8.0, 5.0)  # a swing lasts 8 s plus 5 s for each half turn of angle
_DOUBT_S = 6.0  # the walls start to widen this long before a swing
_COLLAPSE = (0.55, 2.0)  # the doubt collapses outward at this speed (venue radii a second), in 2 s at each LED
_HUE_S = 987.0  # one full rotation of the palette
_ARC = np.array([0.0, 180.0 / _PHI**2, 180.0 + 180.0 / _PHI**2, 180.0], dtype=np.float32)  # hues of the labels 00, 01, 10, 11
_SOFT = 0.16  # seconds: a wall is this much wider than the distance it travels in a second
_GLOW = (0.6, 0.055)  # the glow of a wall falls to 1/e this far from it: LEDs, plus a share of the distance to the heart
_FOG = 0.2  # in doubt a wall is this wide, as a share of the distance to the heart
_LEAN = (0.35, 0.45)  # a colour leans toward its neighbours over this share of the distance to the heart, by at most this share of the short side
_LINE = (0.5, 0.05, 0.2)  # half thickness of the pearl line: LEDs, at most this share of the distance to the heart, plus the distance the wall travels in this many seconds
_AXIS = 0.7  # light on the axis of a cone, as a share of the light on a wall

# Corners of the tetrahedron, one for each label, scaled so that the difference of two dot products is the
# distance to the wall between two cones. A half-turn about x, y or z adds 01, 10 or 11 to every label.
_CORNERS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64) / math.sqrt(8.0)
_HALF_TURNS = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
_TILT = (_ARC[None, :] - _ARC[:, None] + 180.0) % 360.0 - 180.0  # signed hue step from label i to label j
# The lean is the same number of degrees toward the near neighbour and the far one, so a cone stays one colour
# family and the four cones never show a fifth. Toward the complement there is no lean.
_TILT = (np.where(np.abs(_TILT) > 179.0, 0.0, np.clip(_TILT, -_ARC[1], _ARC[1])) * _LEAN[1]).astype(np.float32)
_PEARL = np.array([1.0, 0.88, 0.70], dtype=np.float32)

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
_STEPS = 1440


def _wheel(lightness: float) -> tuple[np.ndarray, np.ndarray]:
    """Colours at even steps of OKLab hue as linear RGB, and the drive of the deep of a cone at each hue.

    Each colour is the most saturated light the LEDs can make at that hue. Hues lighter than `lightness`
    are driven lower, so the four labels sit near one lightness. Warm hues keep a higher deep level.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]
    grid = np.arange(_STEPS) * (360.0 / _STEPS)
    table = np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)
    warm = np.clip(1.0 - np.abs((grid - 85.0 + 180.0) % 360.0 - 180.0) / 60.0, 0.0, 1.0)
    return table.astype(np.float32), (0.42 + 0.26 * warm * warm * (3.0 - 2.0 * warm)).astype(np.float32)


_VIVID, _DEEP = _wheel(0.82)


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@functools.lru_cache(maxsize=512)
def _h01(tag: str, k: int) -> float:
    """Hash of a slot number to [0, 1). The number is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _qmul(a: tuple, b: tuple) -> tuple:
    return (
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


def _qaxis(x: float, y: float, z: float, angle: float) -> tuple:
    s = math.sin(0.5 * angle)
    return (math.cos(0.5 * angle), x * s, y * s, z * s)


@functools.lru_cache(maxsize=64)
def _slot_pose(k: int) -> tuple:
    """Pose of the form in slot k. Slots come in pairs: both share one random pose and differ by a half-turn."""
    u1, u2, u3 = (_h01(f"pose{i}", k // 2) for i in range(3))
    base = (
        math.sqrt(1.0 - u1) * math.sin(_TWO_PI * u2), math.sqrt(1.0 - u1) * math.cos(_TWO_PI * u2),
        math.sqrt(u1) * math.sin(_TWO_PI * u3), math.sqrt(u1) * math.cos(_TWO_PI * u3),
    )  # fmt: skip
    return _qmul(base, _HALF_TURNS[int(_h01("turn", k) * 4.0)])


def _pose(tt: float) -> tuple[tuple, float, float]:
    """Orientation of the form at tt, and for the swing of this slot its age and length in seconds (0, 0 if none)."""
    turn = _TWO_PI * math.fmod(tt / _TURN_S, 1.0)
    wander = _TWO_PI * math.fmod(tt / (_TURN_S * _PHI), 1.0)
    tilt = 1.0 + 0.4 * math.sin(_TWO_PI * math.fmod(tt / (_TURN_S * _PHI**2), 1.0))
    tumble = _qaxis(math.sin(tilt) * math.cos(wander), math.cos(tilt), math.sin(tilt) * math.sin(wander), turn)

    k = math.floor(tt / _SLOT_S)
    before, after = _slot_pose(k - 1), _slot_pose(k)
    rel = _qmul((before[0], -before[1], -before[2], -before[3]), after)
    if rel[0] < 0.0:
        rel = (-rel[0], -rel[1], -rel[2], -rel[3])
    vn = math.sqrt(rel[1] ** 2 + rel[2] ** 2 + rel[3] ** 2)
    if vn < 1e-6:  # the same pose: this slot has no swing
        return _qmul(tumble, after), 0.0, 0.0
    angle = 2.0 * math.atan2(vn, rel[0])
    length = _SWING_S[0] + _SWING_S[1] * angle / math.pi
    age = tt - (k + (8.0 + (_SLOT_S - length - 20.0) * _h01("when", k)) / _SLOT_S) * _SLOT_S
    swing = _qaxis(rel[1] / vn, rel[2] / vn, rel[3] / vn, angle * float(_ss(0.0, 1.0, age / length)))
    return _qmul(tumble, _qmul(before, swing)), age, length


def _matrix(q: tuple) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])  # fmt: skip


def _build(pts: np.ndarray, fixture: np.ndarray | None, key: Any) -> dict[str, Any]:
    n = len(pts)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0

    # The heart: the middle of the densest mass, at its mid height. Outlying fixtures do not pull it.
    heart = np.median(pts, axis=0).astype(np.float64)
    for _ in range(3):
        plan = np.hypot(pts[:, 0] - heart[0], pts[:, 2] - heart[2])
        mass = plan <= max(float(np.median(plan)), 1e-6)
        heart = np.median(pts[mass], axis=0).astype(np.float64)
        heart[1] = float(np.mean(np.percentile(pts[mass, 1], [15.0, 85.0])))
    rel = pts.astype(np.float64) - heart
    radius = np.linalg.norm(rel, axis=1)
    size = max(float(np.percentile(radius, 60.0)), 1e-3)  # radius of the main mass
    led = float(np.clip(pitch, size / 60.0, size / 12.0))  # one LED, the unit of every width

    # Bodies. Seen from the heart, a fixture that stands apart from the main mass lies inside one cone, so
    # it would be one flat colour. Such a fixture is cut about its own middle, by the same four directions.
    # A fixture is one controller's share of a group of LEDs that no wide gap divides.
    if n > 1:
        cells, inv = np.unique(np.floor(pts.astype(np.float64) / (0.2 * size)).astype(np.int64), axis=0, return_inverse=True)
        pairs = cKDTree(cells.astype(np.float64)).query_pairs(1.8, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(len(cells), len(cells)))
        part = connected_components(graph, directed=False)[1][np.ravel(inv)].astype(np.int64)
        if fixture is not None:
            part = part * (int(fixture.max()) + 1) + fixture
        inside = radius < size
        for g in np.unique(part):
            own = part == g
            if own.sum() >= 24 and inside[own].mean() < 0.1:
                rel[own] = pts[own] - np.median(pts[own], axis=0)
        radius = np.linalg.norm(rel, axis=1)
    # A stray point far from the venue must not get a wall of unbounded width.
    far = 12.0 * size
    rel *= np.minimum(1.0, far / np.maximum(radius, 1e-9))[:, None]
    radius = np.minimum(radius, far)

    counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    return {
        "key": key,
        "ref": (None, None),
        "rel": rel.astype(np.float32),
        "radius": radius.astype(np.float32),
        "size": size,
        "led": led,
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0)).astype(np.float32)[:, None],
    }


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render The Optimal Cut onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    doubt = float(np.clip(params.get("doubt", DEFAULTS["doubt"]), 0.0, 1.5))
    depth = float(np.clip(params.get("depth", DEFAULTS["depth"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", DEFAULTS["speed"]))))

    topo = _LIVE.get("topo")
    ids = getattr(ctx, "controller_ids", None)
    # The engine passes the same arrays for as long as a scene lasts, so hashing them every frame is waste.
    if topo is None or topo["ref"][0] is not xyz or topo["ref"][1] is not ids:
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        fixture = None
        if ids is not None and len(ids) == n:
            fixture = np.unique(np.asarray(ids), return_inverse=True)[1].astype(np.int64)
        key = hashlib.blake2b(pts.tobytes() + (b"" if fixture is None else fixture.tobytes()), digest_size=8).digest()
        if topo is None or topo["key"] != key:
            topo = _LIVE["topo"] = _build(pts, fixture, key)
        topo["ref"] = (xyz, ids)
    led, radius = topo["led"], topo["radius"]

    # ── The pose of the form, and how fast it turns ─────────────────────────────────────────────
    q, age, length = _pose(tt)
    q2 = _pose(tt + 0.2)[0]
    dot = min(1.0, abs(q[0] * q2[0] + q[1] * q2[1] + q[2] * q2[2] + q[3] * q2[3]))
    omega = 2.0 * math.acos(dot) / 0.2
    kick, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    if kick or swell or wake:
        # Return on a second axis so the facets trace an arc and the seams stay soft.
        q = _qmul(_qaxis(0, 1, 0, 0.09 * kick), _qmul(_qaxis(1, 0, 0, 0.12 * swell + 0.065 * wake), q))
        omega += 0.16 * kick + 0.14 * swell + 0.08 * wake
    d = topo["rel"] @ (_matrix(q) @ _CORNERS.T).astype(np.float32)  # (N, 4): nearness to each corner

    # ── Walls. Each wall has two widths. The hue changes inside a hairline (tau). Round the hairline
    # lies a glow of full drive in the two colours themselves, never paler. Before and during a swing both widths grow until the four colours run
    # into each other as one smooth field: the relaxation, where each LED holds a direction and no
    # label. When the form settles, the field hardens from the heart outward ─────────────────────────
    tau = np.float32(0.8 * led) + np.float32(_SOFT * omega) * radius
    width = np.float32(_GLOW[0] * led) + np.float32(_GLOW[1] + _SOFT * omega) * radius
    bass, _, _ = params.get("_audio", (0.0, 0.0, 0.0))
    width *= np.float32(1.0 + 0.1 * bass)
    amp = sharp = np.float32(1.0)
    crest = None
    if length > 0.0 and doubt > 0.01 and age > -_DOUBT_S:
        # The delay has a cap, so that the hardening is over at every LED before the next slot starts.
        since = np.float32(age - length) - np.minimum(radius * np.float32(1.0 / (_COLLAPSE[0] * topo["size"])), np.float32(6.0))
        fog = np.float32(min(1.0, doubt / 0.6) * _ss(-_DOUBT_S, -1.0, age)) * (1.0 - _ss(0.0, _COLLAPSE[1], since))
        # The width grows and shrinks by ratio, not by amount: a blend follows 1 / tau, so an even change
        # of tau would rush the last moment of the hardening.
        wide = tau + np.float32(_FOG) * (radius + np.float32(4.0 * led))
        tau = tau * np.power(wide / tau, fog)
        fresh = _ss(0.0, _COLLAPSE[1], since) * (1.0 - _ss(2.0, 5.0, since))  # a new wall is thick, then thins
        width = width * (1.0 + 4.0 * fog + fresh)
        amp = 1.0 - 0.8 * fog
        sharp = 1.0 - _ss(0.02, 0.3, fog)
        if age - length > -1.0:  # the answer leaves the heart as a shell of full light, through cones and fixtures alike
            crest = np.exp(-np.square((since - np.float32(1.0)) * np.float32(1.0 / 0.5)))

    # ── Rounding: each LED leans toward the corners nearest to it ──────────────────────────────────
    top = np.partition(d, 2, axis=1)
    gap = top[:, 3] - top[:, 2]  # distance to the nearest wall
    w = np.exp((d - top[:, 3:4]) / tau[:, None])
    w /= w.sum(axis=1, keepdims=True)
    # Hue is the weighted mean of the four label hues, taken as plain numbers along one arc of the wheel.
    # A mean of numbers cannot cancel, so no blend ever passes through grey.
    turn = 360.0 * math.fmod(tt / _HUE_S, 1.0) + 20.0 * math.sin(_TWO_PI * math.fmod(tt / (144.0 * _PHI), 1.0))
    # Inside its cone a colour leans toward the two neighbours that share a side of the hue rectangle, more
    # the nearer their wall. It cannot lean toward its complement: toward that wall it only pales.
    v = np.exp((d - top[:, 3:4]) / (np.float32(_LEAN[0]) * radius + np.float32(led))[:, None])
    v /= v.sum(axis=1, keepdims=True)
    hue = w @ _ARC + ((w @ _TILT) * v).sum(axis=1)
    hi = ((hue + np.float32(turn + 720.0)) * np.float32(_STEPS / 360.0)).astype(np.intp) % _STEPS

    # ── Light: a cone is deep colour, brighter along its axis, and brightest and palest at its walls,
    # where two cones meet in pearl. All six walls meet at the heart, so the heart is pearl ──────────
    glow = amp * np.exp(-gap / width)
    core = np.clip(gap / (np.float32(0.8165) * radius + np.float32(led)), 0.0, 1.0)  # 0 at a wall, 1 on the axis
    deep = 1.0 - (1.0 - _DEEP.take(hi)) * np.float32(min(1.0, depth / 0.6))
    level = deep + (1.0 - deep) * (glow + (1.0 - glow) * np.float32(_AXIS) * core * core)
    if crest is not None:
        level = level + (1.0 - level) * np.float32(0.7) * crest
    rgb = _VIVID.take(hi, axis=0) * level[:, None]
    # The pearl is a line about an LED thick. Near a heart, where the walls crowd together, it is thinner
    # still (a share of the distance to the heart), so it cannot fill a region. A faster wall gets a
    # thicker line, so that the line never flickers.
    line = np.minimum(np.float32(_LINE[0] * led), np.float32(_LINE[1]) * radius) + np.float32(_LINE[2] * omega) * radius
    line *= np.float32(1.0 + 0.28 * treble)
    line = np.maximum(line, np.float32(1e-6))  # an LED that sits on a heart
    rgb = rgb + (_PEARL - rgb) * (np.float32(0.85) * sharp * np.exp(-np.square(gap / line)))[:, None]

    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
