"""The Sixth Colour: warm moons of five colours, and the cold cyan that appears when two of one colour stand one step apart.

Source: github.com/openai/math, family 158, "The Euclidean plane is not five-colorable" (2026-09-23), a
machine-written manuscript read as raw research data. It claims that every colouring of the plane with five
colours, however wild its colour classes, has two points of one colour at distance exactly one. With the classic
seven-colour honeycomb this leaves 6 or 7 as the chromatic number of the plane.

What the result unlocks, and how the light shows it:

  * Before it, four colours were known to fail (de Grey 2018, a computer-checked graph of 1,581 points). Five
    might still have worked. This is the pure form of channel assignment: give every point a channel so that no
    two points at the critical distance share one. The claim is that five channels can never do it, and that a
    positive share of all pairs at that distance must clash.
  * The proof's first move is to average a colouring over every shift and turn of the plane, so one question is
    left: for a unit arrow u, where is colour(x) = colour(x + u)? That set is what the mode draws in cyan.

The picture:

  * Moons. A handful of large balls of light homed on real LEDs, kept apart as islands on a dark ground.
    Each wears one of five warm colours at full drive and is brightest at its heart. On thin wires a body
    reads only when it is large and moves, so a full moon is about 0.8 units across (most of the depth and
    height of the forest at once) and together the moons hold about a third of the LEDs. The large moons
    ride one shared slow path that carries them a third of the way across the forest in about 15 s, so
    the runs each lights on neighbouring wires move together as one body. Because they travel together
    their distances hold, and each also turns on its own small circle. A moon's radius is at most half the
    width of the fixture it lives on, so a small fixture holds a smaller moon. Every moon is narrower than one unit, so none holds a clash
    inside itself. The homes are packed as close as the island rule allows, which puts neighbours about one
    unit apart: the packing where clashes are most likely.
  * The arrow. One unit arrow u turns through every direction of space, once round in 34 seconds. Nobody sees
    it, only what it does.
  * The clash. An LED at x turns cyan when the point x + u or x - u lies in another moon of the same colour.
    That is the exact clash set of this colouring for this arrow. It shows as two cyan shapes of one outline,
    one arrow apart, born at the same instant, one in each moon of the pair. They cross the two moons in a few
    seconds as the arrow sweeps past.
  * The tie. While a pair clashes, a cyan line joins the two shapes through the ground. It is the arrow
    itself, drawn from a point to its partner. A crest of light runs along it from one moon to the other.
  * The sixth colour. When a clash crosses the heart of a moon, both moons of the pair fill with cyan from the
    heart and keep it for most of a minute. Then the old colour seeps back from the rim and the five try
    again. Moons also change colour now and then by sliding along the hue arc, so no evening has the
    colouring of another.

Limits, stated plainly. The theorem is about the plane, and every flat cut through the venue is such a plane.
In space the bound of six was already known. A handful of balls proves nothing: the piece shows the mechanism.
The ground between the moons carries no label, so the colouring is partial. That some cyan is alive at most
moments comes from the spacing of the moons and the memory, not from the theorem. Cyan inside a lens is a clash
that holds now. Cyan that fills a whole moon is memory of one. The tie is the arrow, not a clash.

Colour (OKLab hue angles, linear light, the controllers run with gamma off):

  * The site is warm. The five labels are equals, so all five run at high drive: magenta, rose, red, coral,
    amber, at the hue angles these LEDs show as five clearly different colours. A moon gets its depth from
    hue, not only from level: from heart to rim its hue turns toward red and magenta, so a dim rim is never
    brown.
  * The sixth is electric cyan, across the wheel from the warm arc. It is the only bright cold light in the piece:
    five channels fail, and what must be added is foreign to them. It runs at full drive. Warm and cyan are
    complements and would mix to grey, so the edge between them holds its drive and shows as a pale line.
  * The ground is deep blue at a quarter of a moon's drive: plainly lit on every wire, never near black, far in hue
    from every warm label and from the cyan, so a moon stands on dark and never fades into it. Its hue leans
    along the arrow, so the ground turns with it. A moon changes colour by rotating its hue,
    never by mixing RGB.

The golden ratio does structural work: the unit is 2 phi radii of the largest moon (a moon is 1 / phi units
wide), the arrow runs a golden spiral over the sphere (periods 34 s and 34 phi s) so it never retraces a path,
the crest on a tie takes phi^2 seconds per arrow length, and every moon's orbit period, orbit tilt and colour
changes are spaced by the golden sequence, so no two moons move or change together.

Nothing loops and nothing is stored. The clock is wall time, positions are closed-form in time, and the memory
of a clash is recomputed from the closed-form past. Nothing dims for an event.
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

NAME = "The Sixth Colour"
DESCRIPTION = (
    "Channel assignment in its pure form: give every point one of five channels so that no two points at the "
    "critical distance share one. A new proof claims it cannot be done. Warm moons of five colours ride through "
    "the whole place, and whenever two of one colour stand exactly one step apart a cold cyan phase crosses "
    "both at once, tied by a thin line. A moon crossed in full stays cyan for a while: the sixth colour."
)
DEFAULTS = {
    "speed": 1.0,
    "sixth": 0.7,
    "drift": 1.0,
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
# The venue cache lives here, not in ctx.state, which Studio clears each time a controller drops or returns.
_LIVE: dict[str, Any] = {}

_RADIUS = 20.0  # radius of a full-size moon, in LED pitches: a body across several strands, not a dash
_SMALL = 2.0  # a moon's radius is at most the width of its fixture over this
_LINK = 6.0  # LEDs closer than this many pitches belong to one fixture
_APART = 1.42  # homes stand this many summed radii apart or more, so orbiting centres never come within 2.6 radii
_ORBIT = 0.12  # radius of each moon's own small circle, in moon radii at full drift
_TRAVEL = 0.75  # how far the large moons travel together from their homes, in radii of the largest moon
_TRAVEL_S = 30.0  # seconds for the large moons to cross their path and back: a third of the forest in about 15 s
_TIDE = np.array([1.0, 0.4, 1.0]) / math.sqrt(2.16)  # the shared path's reach along x, y (up) and z, at most 1 in all
_MOST = 60  # the moon index rides in six bits of a float, so there are never more than 64
_UNIT = 2.0 * _PHI  # the proof's unit of length, in radii of the largest moon. A moon is 1 / phi units wide
_ARROW_S = 34.0  # seconds for the arrow to go once round
_HOLD_S = 34.0  # seconds one label lasts on a moon, times 5
_SLIDE_S = 13.0  # seconds a moon takes to slide to its next colour
_KEEP_S = 72.0  # longest time a moon keeps the sixth colour
_SEEP_S = 8.0  # seconds the old colour takes to seep back
_FILL_S = 5.0  # seconds a moon takes to fill with cyan once its pair has aligned
_EDGE = 12.0  # softness of a cyan edge, in LED pitches: wide enough that a sweeping edge never steps an LED hard
_FULL = 0.9  # closer than this, in radii, the clash has crossed the moon's heart
_CORE = 1.0  # how far out kept cyan reaches, in radii: the rim keeps the moon's own colour
_LABELS = np.array([342.0, 364.0, 389.0, 422.0, 452.0])  # magenta, rose, red, coral, amber: five hues these LEDs show as clearly different
_RIM_TURN = (10.0, 8.0)  # degrees a moon's hue turns back at its rim: 10 for magenta, 8 more per label, so amber falls to red-orange
_GROUND_HUE = 262.0  # deep blue: far from every warm label and from the cyan, so the moons stand on dark
_GROUND = 0.25  # the ground at a quarter of a moon's drive: plainly lit on a rig at low master brightness, never near black
_MOAT = 0.3  # how far the ground falls in the dark ring round each moon, which makes the moon an island
_CYAN_HUE = 198.0
_SHADES = np.linspace(-1.0, 1.0, 64)

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB: the most saturated light the LEDs make at each hue.

    Hues lighter than `lightness` are driven lower, so amber does not outshine red and magenta.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.86)  # the five labels and the ground
_VIVID32 = _VIVID.astype(np.float32)
_BRIGHT = _wheel(2.0)  # the sixth colour, at full drive


def _at_hue(table: np.ndarray, deg: Any) -> np.ndarray:
    u = np.asarray(deg, dtype=np.float64) % 360.0 * 2.0
    i = np.floor(u).astype(np.intp)
    f = (u - i)[..., None]
    return table[i % 720] * (1.0 - f) + table[(i + 1) % 720] * f


def _ss(x: Any) -> Any:
    u = np.minimum(np.maximum(x, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _h01(tag: str, k: int) -> float:
    """Hash of an unbounded counter to [0, 1), so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _homes(pts: np.ndarray, size: np.ndarray, roams: np.ndarray, reach: float) -> list[int]:
    """Real LEDs to home the moons on: each the nearest LED that stands clear of all homes chosen before it.

    Taking the nearest clear LED packs the moons as close as the rule allows, so each has neighbours about one unit away.
    Moons that travel together keep their distances, so only a pair of one that travels and one that stays needs the
    extra room of the shared path.
    """
    homes = [int(np.argmin(np.linalg.norm(pts - np.median(pts, axis=0), axis=1)))]

    def clear(b: int) -> np.ndarray:
        return np.linalg.norm(pts - pts[b], axis=1) / (_APART * (size + size[b]) + reach * (roams != roams[b]))

    score = clear(homes[0])
    while len(homes) <= _MOST:
        best = int(np.argmin(np.where(score >= 1.0, score, np.inf)))
        if score[best] < 1.0:
            break
        homes.append(best)
        score = np.minimum(score, clear(best))
    return homes


def _build_venue(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    n = len(pts)
    p64 = pts.astype(np.float64)
    tree = cKDTree(pts)
    near = tree.query(pts, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0

    # Fixtures: LEDs joined by short gaps. A moon is at most a ninth of the width of its fixture.
    links = tree.query_pairs(_LINK * pitch, output_type="ndarray")
    fixture = connected_components(coo_matrix((np.ones(len(links), dtype=bool), (links[:, 0], links[:, 1])), shape=(n, n)), directed=False)[1]
    middle = np.stack([np.bincount(fixture, weights=p64[:, c]) for c in range(3)], axis=1) / np.bincount(fixture)[:, None]
    reach = np.zeros(len(middle))
    np.maximum.at(reach, fixture, np.linalg.norm(p64 - middle[fixture], axis=1))
    grow = 1.0
    while True:  # a venue too large for 60 full-size moons gets larger moons
        size = np.clip(2.0 * reach[fixture] / _SMALL, 3.0 * pitch, _RADIUS * pitch) * grow
        roams = size >= 0.6 * size.max()  # the large moons travel together, the small ones keep to their fixtures
        homes = _homes(p64, size, roams, _TRAVEL * float(size.max()))
        if len(homes) <= _MOST:
            break
        grow *= 1.25
    home, radius = p64[homes], size[homes]
    count = len(homes)
    unit = _UNIT * float(radius.max())

    mid = p64.mean(axis=0)  # distances are worked about the middle, to keep float32 exact enough
    off = (pts - mid).astype(np.float32)
    norm2 = np.einsum("ij,ij->i", off, off)
    k = np.arange(count)
    turn = np.mod(np.outer(k + 1.0, [1.0 / _PHI, 1.0 / _PHI**2, 1.0 / _PHI**3]), 1.0)  # golden sequences, one per axis
    axis = np.stack([np.sqrt(1.0 - (1.0 - 2.0 * turn[:, 1]) ** 2) * np.cos(_TWO_PI * turn[:, 2]), 1.0 - 2.0 * turn[:, 1], np.sqrt(1.0 - (1.0 - 2.0 * turn[:, 1]) ** 2) * np.sin(_TWO_PI * turn[:, 2])], axis=1)
    frame = np.linalg.qr(np.stack([axis, np.roll(axis, 1, axis=1), np.roll(axis, 2, axis=1)], axis=2))[0]  # three unit axes at right angles per moon
    pair_a, pair_b = np.triu_indices(count, 1)
    # Damp only clusters far denser than the venue's norm, so ordinary strands keep a gain of exactly 1.
    counts = np.asarray(tree.query_ball_point(pts, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (1.8 * max(1.0, float(np.median(counts)))))
    return {
        "key": key,
        "ref": None,
        "pts": pts,
        "pitch": pitch,
        "mid": mid,
        "lifted": np.ascontiguousarray(np.column_stack([off, np.ones(n, dtype=np.float32), norm2]).T),
        "slack": np.float32(2e-5 * (math.sqrt(float(norm2.max())) + unit + float(radius.max())) ** 2 / float(radius.min()) ** 2),
        "index": np.arange(count, dtype=np.int32)[:, None],
        "home": home,
        "radius": radius,
        "roam": (_TRAVEL * float(radius.max())) * roams[homes].astype(np.float64),
        "unit": unit,
        "crisp": (radius / (3.0 * pitch)).astype(np.float32),  # the edge of a moon is three LEDs wide, so it never steps hard on the dark ground
        "edge": (radius / np.minimum(_EDGE * pitch, 0.9 * radius)).astype(np.float32),
        "period": 12.0 * _PHI ** turn[:, 0],  # each moon rides a circle once in 12 to 19 s, and the circle tilts over minutes
        "phase": turn[:, 1:],
        "frame": frame,
        "stagger": np.mod(k / _PHI, 1.0),  # when in the cycle each moon changes colour
        "pair_a": pair_a,
        "pair_b": pair_b,
        "pair_r": 0.5 * (radius[pair_a] + radius[pair_b]),
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * np.float32(255.0))[:, None],
        "labels": {},
        "past": {},
    }


def _arrow(tt: float) -> np.ndarray:
    """The unit arrow at time tt: a golden spiral over the sphere, so it never retraces a path."""
    az = _TWO_PI * math.fmod(tt / _ARROW_S, 1.0)
    up = 0.92 * math.sin(_TWO_PI * math.fmod(tt / (_ARROW_S * _PHI), 1.0))
    flat = math.sqrt(1.0 - up * up)
    return np.array([flat * math.cos(az), up, flat * math.sin(az)])


def _moons(venue: dict[str, Any], tt: float, drift: float) -> tuple[np.ndarray, np.ndarray]:
    """Where every moon is at time tt, and its place on the five-hue arc (0 to 4, between two while it slides)."""
    # A circle of fixed radius, so two moons never come closer than their homes allow. Its plane tilts slowly.
    go = _TWO_PI * (np.mod(tt / venue["period"], 1.0) + venue["phase"][:, 0])
    tilt = _TWO_PI * (np.mod(tt / (venue["period"] * _PHI**3), 1.0) + venue["phase"][:, 1])
    swing = np.einsum("kij,kj->ki", venue["frame"], np.stack([np.cos(go), np.sin(go) * np.cos(tilt), np.sin(go) * np.sin(tilt)], axis=1))
    # The large moons also ride one shared slow path, so they cross the forest while their distances hold.
    tide = _TIDE * np.sin(_TWO_PI * np.mod(tt / (_TRAVEL_S * np.array([1.0, _PHI**2, _PHI])), 1.0) + np.array([0.0, 1.0, 2.0]))
    centre = venue["home"] + drift * ((_ORBIT * venue["radius"])[:, None] * swing + venue["roam"][:, None] * tide)
    cycle = tt / (5.0 * _HOLD_S) + venue["stagger"]
    seg = np.floor(cycle).astype(np.int64)
    memo = venue["labels"]
    label = memo.get(seg.tobytes())
    if label is None:  # some moon started a new colour: draw the labels again, each from its own unbounded counter
        if len(memo) > 64:
            memo.clear()
        label = memo[seg.tobytes()] = np.array([[float(int(_h01(f"label:{i}", s - back) * 5.0)) for i, s in enumerate(seg.tolist())] for back in (0, 1)])
    slide = _ss((cycle - seg) * (5.0 * _HOLD_S / _SLIDE_S))
    return centre, label[1] + (label[0] - label[1]) * slide


def _nearest(venue: dict[str, Any], centre: np.ndarray, lifted: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For every LED, or for the lifted LEDs given: its moon, and its distance from that moon's centre in radii.

    The moons are islands, so a point lies inside at most one, and that one is nearest in radii.
    One product gives every squared distance, held just above zero by a small slack. A positive
    float32 sorts like its bit pattern, so the moon index rides in the six lowest bits and one
    minimum finds both. That is several times faster than argmin over the short axis.
    """
    c = (centre - venue["mid"]).astype(np.float32)
    per = (1.0 / venue["radius"] ** 2).astype(np.float32)
    lift = np.empty((len(c), 5), dtype=np.float32)
    lift[:, :3], lift[:, 3], lift[:, 4] = np.float32(-2.0) * c * per[:, None], np.einsum("ij,ij->i", c, c) * per + venue["slack"], per
    key = (lift @ (venue["lifted"] if lifted is None else lifted)).view(np.int32)
    np.bitwise_and(key, np.int32(-64), out=key)
    np.bitwise_or(key, venue["index"], out=key)
    best = key.min(axis=0)
    return best & np.int32(63), np.sqrt(np.maximum(np.bitwise_and(best, np.int32(-64)).view(np.float32) - venue["slack"], np.float32(0.0)))


def _aligned(venue: dict[str, Any], tt: float, drift: float, expansion: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The moons at time tt and the same-coloured pairs that stand about one arrow apart.

    Returns the moon centres and hue places. Per moon: how fully its best pair is aligned, and whether it
    holds any cyan lens. Per clashing pair: the point midway between its two moons, and how strong the clash is.
    """
    centre, place = _moons(venue, tt, drift)
    a, b = venue["pair_a"], venue["pair_b"]
    full, lens = np.zeros(len(centre)), np.zeros(len(centre), dtype=bool)
    same = 1.0 - 2.0 * np.abs(place[a] - place[b])
    live = np.flatnonzero(same > 0.0)
    a, b, same = a[live], b[live], same[live]
    gap = centre[b] - centre[a]
    arrow = _arrow(tt) * venue["unit"]
    # x in moon a clashes when x + arrow or x - arrow lies in moon b. Miss is how far b is from that spot, in radii.
    miss = np.minimum(np.linalg.norm(gap - arrow, axis=1), np.linalg.norm(gap + arrow, axis=1)) / venue["pair_r"][live]
    hit = np.flatnonzero(miss < 2.0 * expansion)  # the shifted copy of one moon reaches into the other
    a, b, same, miss = a[hit], b[hit], same[hit], miss[hit]
    whole = _ss((1.8 * _FULL - miss) / (0.8 * _FULL)) * same
    np.maximum.at(full, a, whole)
    np.maximum.at(full, b, whole)
    lens[a] = lens[b] = True
    return centre, place, full, lens, 0.5 * (centre[a] + centre[b]), _ss(2.0 - miss / expansion) * same


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render The Sixth Colour onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    sixth = float(np.clip(params.get("sixth", DEFAULTS["sixth"]), 0.0, 1.0))
    drift = float(np.clip(params.get("drift", DEFAULTS["drift"]), 0.0, 1.0))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))

    venue = _LIVE.get("venue")
    if venue is None or venue["ref"] is not xyz:  # the engine passes one array per scene, so hashing every frame is waste
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
        if venue is None or venue["key"] != key:
            venue = _LIVE["venue"] = _build_venue(pts, key)
        venue["ref"] = xyz
    pts, unit = venue["pts"], venue["unit"]

    # ── The moons now, and what each remembers: a pair aligned in full keeps the sixth colour ───────
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    # Keep some volume on the release so quick notes do not strobe the rim.
    expansion = 1.0 + 0.14 * beat + 0.13 * echo
    centre, place, full, lens, tie_mid, tie = _aligned(venue, tt, drift, expansion)
    if swell or beat != echo:
        # The attack carries the moons along the arrow, then they settle back through
        # the cross-current. Move the ties with them so a pair stays one arrow apart.
        slide = _arrow(tt + _ARROW_S / 4.0) * swell + _arrow(tt) * (0.35 * (beat - echo))
        shift = slide * (drift * min(0.38 * venue["radius"].max(), 6.0 * venue["pitch"]))
        centre += shift
        tie_mid += shift
    # A moon that was crossed in full fills with cyan from its heart over a few seconds and holds it.
    keep = np.zeros(len(full))
    hold = 2.0 * _SEEP_S + (_KEEP_S - 2.0 * _SEEP_S) * sixth
    past = venue["past"]
    if len(past) > 256:
        past.clear()
    tick = math.floor(tt)
    for back in range(int(hold) + 1):  # one look a second into the closed-form past, each computed once
        memo = (tick - back, drift)
        then = past.get(memo, past)
        if then is past:
            then = _aligned(venue, float(tick - back), drift)[2]
            then = past[memo] = then if then.any() else None
        age = tt - (tick - back)
        if then is not None and age < hold:
            rise, wane = min(1.0, age / _FILL_S), min(1.0, (hold - age) / _SEEP_S)
            keep = np.maximum(keep, then * (rise * rise * (3.0 - 2.0 * rise) * wane * wane * (3.0 - 2.0 * wane)))

    # ── Every LED: which moon it is in, if any ──────────────────────────────────────────────────────
    moon, rho = _nearest(venue, centre)
    rho /= np.float32(expansion)
    # Widen the penumbra as a phrase carries a moon across the strands.
    crisp = venue["crisp"][moon] / np.float32(1.0 + 0.45 * swell)
    inside = _ss((np.float32(1.0) - rho) * crisp + np.float32(0.5))
    fall = rho * rho

    # ── Colour: five warm hues, each turning toward red at its rim, on a wine ground that leans along the arrow ──
    sway = 3.0 * math.sin(_TWO_PI * math.fmod(tt / 89.0, 1.0)) + 1.5 * math.sin(_TWO_PI * math.fmod(tt / (89.0 * _PHI), 1.0))
    heart = (2.0 * (np.interp(place, np.arange(5.0), _LABELS) + sway)).astype(np.float32)
    rim = (2.0 * (_RIM_TURN[0] + _RIM_TURN[1] * place)).astype(np.float32)
    shade = _VIVID32.take((heart[moon] - rim[moon] * fall).astype(np.intp) % 720, axis=0)
    arrow = _arrow(tt).astype(np.float32)
    along = pts @ arrow
    wave = along * np.float32(_TWO_PI / unit)  # one turn per arrow length, so partners one arrow apart share a phase
    shades = (_at_hue(_VIVID, _GROUND_HUE + sway + 8.0 * _SHADES) * _GROUND).astype(np.float32)
    ground = shades.take(((np.sin(np.float32(0.5) * wave + np.float32(_TWO_PI * math.fmod(tt / 144.0, 1.0))) + np.float32(1.0)) * np.float32(31.5)).astype(np.intp), axis=0)
    bass, _, high = params.get("_audio", (0.0, 0.0, 0.0))
    body = (np.float32(1.0) - np.float32(0.4 - 0.05 * bass) * fall)[:, None]  # brightest at the heart: a ball, not a patch
    ground *= (np.float32(1.0) - np.float32(_MOAT) * _ss((np.float32(1.5) - rho) * np.float32(3.0)))[:, None]
    lit = shade * body
    # A pale hot core in the inner half: a lit sphere, not a flat patch of colour.
    core = _ss((np.float32(0.5 + 0.09 * treble) - rho) * np.float32(2.0))
    lit += (lit.max(axis=1, keepdims=True) - lit) * (np.float32(0.5 + 0.04 * high) * core)[:, None]
    rgb = ground + (lit - ground) * inside[:, None]

    if sixth > 0.01:
        crest = np.sin(wave - np.float32(_TWO_PI * math.fmod(tt / _PHI**2, 1.0) + 1.8 * treble))  # runs along the arrow, from a point to its partner
        # ── Cyan: exactly the LEDs whose point one arrow away lies in a moon of the same colour ─────
        # The lens in one moon and the lens in its partner are the same shape, one arrow apart, at the same instant.
        match = np.maximum(1.0 - 2.0 * np.abs(place[:, None] - place[None, :]), 0.0).astype(np.float32)
        some = np.flatnonzero(lens[moon] & (inside > 0.0))  # only the moons that hold a lens need the look one arrow away, out to the soft rim
        depth, live = np.full(n, np.float32(-1.0)), np.zeros(n, dtype=np.float32)
        if len(some):
            step = _arrow(tt) * unit
            lifted, mine = np.ascontiguousarray(venue["lifted"][:, some]), moon[some]
            deep = np.full(len(some), np.float32(-1.0))
            for sign in (-1.0, 1.0):
                other, far = _nearest(venue, centre - sign * step, lifted)  # the moon that holds the point one arrow away
                far /= np.float32(expansion)
                deep = np.maximum(deep, (np.float32(1.0) - far) * venue["edge"][other] * match[mine, other])
            depth[some] = deep
            live[some] = _ss(deep)
        # Kept cyan is a ball round the moon's heart. The old colour seeps back from the rim as it shrinks.
        depth = np.maximum(depth, (keep.astype(np.float32)[moon] * np.float32(_CORE + 0.15) - np.float32(0.15) - rho) * np.float32(2.5))
        cold = _ss(depth) * inside

        # ── The tie: the arrow itself, drawn through the ground from each clashing point to its partner ──
        strong = np.flatnonzero(tie > 0.02)
        if len(strong):
            m = (tie_mid[strong] - venue["mid"]).astype(np.float32)
            lift = np.empty((len(m), 5), dtype=np.float32)
            lift[:, :3], lift[:, 3], lift[:, 4] = np.float32(-2.0) * m, np.einsum("ij,ij->i", m, m), 1.0
            run = (along - np.float32(venue["mid"] @ arrow))[None, :] - (m @ arrow)[:, None]  # place along each tie, from its middle
            side = lift @ venue["lifted"] - run * run  # squared distance from each tie's line
            thick = np.float32(1.0 / (4.5 * venue["pitch"]) ** 2)
            line = _ss(np.float32(1.0) - side * thick) * _ss((np.float32(0.5 * unit) - np.abs(run)) * np.float32(1.0 / (_EDGE * venue["pitch"])))
            # The tie shows in the ground only. Cyan inside a moon is always a clash or the memory of one.
            line = (line * tie[strong].astype(np.float32)[:, None]).max(axis=0) * (np.float32(1.0) - inside)
            cold = np.maximum(cold, line * (np.float32(0.55) + np.float32(0.45) * crest))
            live = np.maximum(live, line)

        lit = np.flatnonzero(cold > 0.0)
        if len(lit):
            # A clash that holds now shimmers between cyan and azure as the crest passes. Kept cyan is still.
            ice = _at_hue(_BRIGHT, _CYAN_HUE + sway + 8.0 * crest[lit] * live[lit]).astype(np.float32)
            ice *= (np.float32(1.0) - np.float32(0.35) * fall[lit] * inside[lit])[:, None]
            mix, warm = cold[lit][:, None], rgb[lit]
            blend = warm + (ice - warm) * mix
            # Warm and cyan are complements, so a plain mix passes through grey. Hold the drive up, and the edge is a pale line.
            level = warm.max(axis=1) + (ice.max(axis=1) - warm.max(axis=1)) * cold[lit]
            rgb[lit] = blend * (level / np.maximum(blend.max(axis=1), np.float32(1e-3)))[:, None]

    # Share light from the heart with the expanding rim to steady the room's overall brightness.
    if expansion > 1.0:
        rgb *= (np.float32(1.0) - np.float32(1.0 - expansion ** -1.5) * inside)[:, None]

    # ── Dense-cluster damping and a clean dark floor ────────────────────────────────────────────────
    out = np.minimum(rgb * venue["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.rint(out).astype(np.uint8)  # out is already inside 0 to 255
