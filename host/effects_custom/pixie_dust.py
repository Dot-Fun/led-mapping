"""Pixie Dust — white fairies fly through a deep landscape of purple, blue, green and burgundy.

Physical model (all fields are continuous world-space 3D, no controller names):
  - The landscape is one ordered ring of deep colour: purple, burgundy, dark green and blue.
    It lies in slanted shells around the foot of the venue and flows outward, so the heart of
    the venue turns purple, then burgundy, then green, then blue, once per round.
  - Slow arcs of brightness swirl around the vertical axis like the arms of a galaxy, and a
    soft shimmer crosses them like light under water. Every viewing angle sees the same show.
  - Fairies are white points that race along the strands. Each one leaves a trail of
    glitter, and her dust showers onto the lights below.
  - Silver stars twinkle in drifting patches. The magic grows each round: more fairies, more
    stars.
  - On every third purple the whole venue turns violet and holds its breath. Three white
    lights shoot through it, one after another, each a comet with a silver tail. Their dust
    pours down the strands, and a bloom of stars spreads from the heart before the landscape
    returns to burgundy and green.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

NAME = "Pixie Dust"
DESCRIPTION = (
    "White glittering fairies race through a deep landscape of purple, blue, dark green and "
    "burgundy. On every third purple, three white comets shoot through and rain pixie dust."
)
DEFAULTS = {
    "speed": 1.0,
    "landscape": 0.7,
    "fairies": 0.8,
    "dust": 0.7,
    "magic": 0.0,
}

_TWO_PI = 2.0 * math.pi
_STATE_KEY = "pixie_dust_topo"
_WAKE_KEY = "pixie_dust_wake"

_ROUND_SECONDS = 52.0  # purple -> burgundy -> green -> blue at the heart of the venue
_GRAND_SECONDS = 3.0 * _ROUND_SECONDS
_CLIMAX = 2.0 * _ROUND_SECONDS + 2.0  # the third purple: the first white light launches
_SHOT_GAP = 1.3  # "a white, a white, a white"
_SHOT_SECONDS = 1.6  # time for one white light to cross a full _SHOT_REACH of strand
_SHOT_REACH = 5.0  # scale-free units of strand that one white light crosses
_SHOT_HEAD, _SHOT_TAIL = 3.0, 24.0  # LEDs: radius of the white head, length of the silver tail
_SHOT_AFTERGLOW = 1.3  # seconds for the line a white light draws to fade
_SHOT_AURA_R = 0.22
_WAKE_LIFE = 3.0  # seconds for the dust of a white light to fade
_FALL_SPEED = 0.13  # scale-free units per second: how fast dust sinks
_BLOOM_SPEED = 0.55  # scale-free units per second: how fast the bloom of stars spreads from the heart

# Landscape ring in linear light (controllers show realtime data without gamma correction).
# Purple and blue run at full depth. Green and burgundy stay dark, as a landscape should.
# Burgundy has night water on both sides: toward purple so the two never mix into pink, and
# toward green so the two never mix into amber.
_PALETTE = np.array(
    [
        (0.50, 0.00, 1.00),  # purple
        (0.22, 0.00, 0.80),
        (0.10, 0.00, 0.46),  # night water
        (0.32, 0.00, 0.09),
        (0.46, 0.00, 0.11),  # burgundy
        (0.40, 0.00, 0.11),
        (0.10, 0.00, 0.46),  # night water
        (0.02, 0.04, 0.46),
        (0.00, 0.16, 0.30),
        (0.00, 0.34, 0.07),  # dark green
        (0.00, 0.36, 0.14),
        (0.00, 0.30, 0.26),
        (0.00, 0.14, 1.00),  # blue
        (0.05, 0.00, 1.00),
        (0.26, 0.00, 1.00),
    ],
    dtype=np.float32,
)
_RING_BURGUNDY, _RING_GREEN = 4.4 / 15.0, 9.6 / 15.0
_HUE_K = 0.44  # turns of the ring per scale-free unit of distance from the foot
_HUE_OFFSET = 0.05  # puts the heart of the venue on purple at the middle of the first era
_HUE_SWIRL = 0.09
_HUE_TILT = 0.20  # turns of the ring per unit of height: the colour bands lie on a slant
_FOOT = np.array([0.0, -0.25, 0.0], dtype=np.float32)
_FLAT = np.array([1.0, 1.5, 1.0], dtype=np.float32)
_ARC_LEN = 0.62  # distance between two arcs of brightness
_ARC_SPEED = 0.06  # scale-free units per second, outward
_ARM_TURN_SECONDS = 50.0
_GLOW_FLOOR = 0.60  # the dim glow between arcs keeps every strand whole
_AXIS_RADIUS = 0.25
# Underwater shimmer: two slow gratings (wave vector, rad/s).
_K_SHIMMER = np.array([(5.5, 7.0, 3.0), (-4.0, 6.0, 6.5)], dtype=np.float32)
_F_SHIMMER = np.array([0.31, -0.23], dtype=np.float64)
# Patches where silver stars gather (wave vector, rad/s).
_K_PATCH = np.array([(2.6, 3.4, -1.9), (-2.2, 2.0, 3.1)], dtype=np.float32)
_F_PATCH = np.array([0.050, -0.037], dtype=np.float64)

_WHITE = np.array([1.0, 1.0, 1.0], dtype=np.float32)
_SILVER = np.array([0.62, 0.78, 1.0], dtype=np.float32)
_LILAC = np.array([0.55, 0.42, 1.0], dtype=np.float32)  # everyday stars are lilac or ice blue: only fairies are white
_ICE = np.array([0.35, 0.62, 1.0], dtype=np.float32)

# Fairies: each one appears on a strand, races along it, hovers and fades. One flight
# takes _FLIGHT seconds, then she appears somewhere else.
_N_FAIRIES = 8
_FLIGHT = np.array([3.1, 3.7, 2.8, 4.1, 3.4, 3.0, 3.9, 2.9], dtype=np.float64)
_FLIGHT_OFFSET = np.arange(_N_FAIRIES, dtype=np.float64) * 17.37
_WAKE_AT = np.linspace(0.0, 0.9, _N_FAIRIES).astype(np.float32)  # magic level that calls each fairy
_FAIRY_SPEED = 0.55  # scale-free units of strand per second
_FAIRY_HEAD, _FAIRY_TRAIL = 1.6, 14.0  # LEDs: radius of the white head, length of the glitter trail
_DUST_R, _DUST_DROP = 0.09, 0.40  # her dust falls this wide and this far
_MIN_STRAND = 12  # LEDs: shorter runs of lights are not flown


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    u = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _mod2pi(t64: float, rates64: np.ndarray, offsets64: np.ndarray | float = 0.0) -> np.ndarray:
    """Reduce phases modulo 2*pi in float64 so months of uptime lose no precision."""
    return np.mod(t64 * rates64 + offsets64, _TWO_PI).astype(np.float32)


def _ring(pos: np.ndarray) -> np.ndarray:
    """Look a ring position (in turns) up in the palette, blending between neighbour stops."""
    x = np.mod(pos, 1.0) * np.float32(len(_PALETTE))
    i = np.minimum(x.astype(np.intp), len(_PALETTE) - 1)
    f = (x - i)[:, None]
    return _PALETTE[i] * (1.0 - f) + _PALETTE[(i + 1) % len(_PALETTE)] * f


def _hash01(a: np.ndarray) -> np.ndarray:
    """Deterministic value in [0, 1) for each int64 in `a`."""
    x = a.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(29)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(32)
    return (x >> np.uint64(40)).astype(np.float32) * np.float32(1.0 / (1 << 24))


def _bell(d2: np.ndarray, radius2: np.ndarray | float) -> np.ndarray:
    """Smooth glow that reaches zero at the given squared radius. Several times cheaper than exp."""
    return np.square(np.maximum(1.0 - d2 / radius2, 0.0))


def _sparkle(t64: float, rate: np.ndarray, phase: np.ndarray, seed: np.ndarray, half: float, keep: float = 0.34) -> np.ndarray:
    """One twinkle per slot of 1/rate seconds, each with its own random brightness.

    Only the fraction `keep` of the LEDs light in any slot, so glitter is single points,
    never a solid run.
    """
    x = t64 * rate + phase
    slot = np.floor(x)
    f = (x - slot).astype(np.float32)
    bump = np.square(np.clip(1.0 - np.square((f - 0.5) / np.float32(half)), 0.0, 1.0))
    h = _hash01(slot.astype(np.int64) * 1000003 + seed)
    return bump * np.clip((h - np.float32(1.0 - keep)) * 6.0, 0.0, 1.0)


def _build_topology(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    """Precompute scale-free coordinates, dense-cluster damping, strands and glitter seeds."""
    n = len(pts)
    # The median puts the origin where the LEDs are, even in a long or lopsided venue.
    center = np.median(pts, axis=0).astype(np.float32)
    spread = np.percentile(pts, 90.0, axis=0) - np.percentile(pts, 10.0, axis=0)
    half_scale = max(0.35, 0.6 * float(np.max(spread)))
    p = ((pts - center[None, :]) / np.float32(half_scale)).astype(np.float32)

    density_gain = np.ones(n, dtype=np.float32)
    if n > 8:
        sq = np.sum(pts * pts, axis=1)
        counts = np.ones(n, dtype=np.float32)
        rad2 = np.float32((0.060 * half_scale) ** 2)
        for s0 in range(0, n, 512):
            blk = sq[s0 : s0 + 512, None] + sq[None, :] - 2.0 * (pts[s0 : s0 + 512] @ pts.T)
            counts[s0 : s0 + 512] = np.maximum(1.0, np.sum(blk < rad2, axis=1))
        excess = np.maximum(1.0, counts / (1.5 * max(1.0, float(np.median(counts)))))
        density_gain = np.clip(1.0 / np.sqrt(excess), 0.25, 1.0).astype(np.float32)

    # Strands: runs of LEDs that follow each other in the map at about one pitch. Fairies and
    # white lights race along them, so their motion reads from every side. A jump between two
    # LEDs, or a pile of LEDs on one spot, ends a strand.
    link = np.linalg.norm(np.diff(p, axis=0), axis=1) if n > 1 else np.zeros(0, dtype=np.float32)
    pitch = float(np.median(link[link > 1e-6])) if np.any(link > 1e-6) else 0.03
    cuts = np.flatnonzero((link > 4.0 * pitch) | (link < 0.2 * pitch))
    seg_start = np.concatenate([[0], cuts + 1])
    seg_len = np.concatenate([cuts + 1, [n]]) - seg_start
    keep = seg_len >= _MIN_STRAND
    if not np.any(keep):  # no strands to speak of: fly the whole map as one
        seg_start, seg_len, keep = np.array([0]), np.array([n]), np.array([True])
    seg_start, seg_len = seg_start[keep], seg_len[keep]

    rng = np.random.default_rng(20261207)
    rel = p - _FOOT[None, :]
    return {
        "key": key,
        "p": p,
        "d": np.sqrt(np.sum(np.square(rel * _FLAT), axis=1)),
        "theta": np.arctan2(p[:, 2], p[:, 0]),
        "axis": _smoothstep(0.0, _AXIS_RADIUS, np.hypot(p[:, 0], p[:, 2])),
        "density_gain": density_gain,
        "pitch": pitch,
        "seg_start": seg_start,
        "seg_len": seg_len,
        "seg_cum": np.cumsum(seg_len),
        "seg_mid": np.stack([p[a : a + b].mean(axis=0) for a, b in zip(seg_start, seg_len)]),
        "seg_long": np.argsort(-seg_len, kind="stable"),
        "led_u": rng.random(n).astype(np.float32),
        "tint": (rng.random(n) < 0.5)[:, None],
        "fast_rate": rng.uniform(1.3, 2.3, size=n),
        "slow_rate": rng.uniform(0.20, 0.30, size=n),
        "phase": rng.uniform(0.0, 1.0, size=n),
        "seed": np.arange(n, dtype=np.int64),
    }


def _magic(g: float) -> float:
    """Magic level over one grand cycle: it grows to the third purple, then settles."""
    if g < _CLIMAX:
        return 0.35 + 0.65 * (g / _CLIMAX) ** 1.5
    return 1.0 - 0.65 * float(_smoothstep(_CLIMAX + 14.0, _GRAND_SECONDS, g))


def _place(topo: dict[str, Any], seg: int, h_off: float, h_dir: float, want: float) -> tuple[int, int, float, float, float]:
    """Lay a flight of `want` LEDs on strand `seg`: (first LED, strand length, start, direction, length)."""
    s0, length = int(topo["seg_start"][seg]), int(topo["seg_len"][seg])
    travel = float(min(want, length - 1))
    slack = (length - 1) - travel
    if h_dir < 0.5:
        return s0, length, h_off * slack, 1.0, travel
    return s0, length, (length - 1) - h_off * slack, -1.0, travel


def _build_wake(topo: dict[str, Any], event: int) -> dict[str, Any]:
    """Flights of the three white lights of one climax, and the dust each one leaves.

    For each white light and LED: how much dust reaches the LED, and when. Dust falls from
    the path, so LEDs under the path catch it later than LEDs on the path.
    """
    p = topo["p"]
    longest = topo["seg_long"]
    want = _SHOT_REACH / topo["pitch"]
    # The three lights take three strands as far apart as the venue allows, so they cross
    # the left, the middle and the right of it.
    # Strands far from the heart are left out when the body of the venue has three or more.
    n_long = max(min(3, len(longest)), int(np.sum(topo["seg_len"] >= 0.5 * want)))
    longest = longest[:n_long]
    central = longest[np.hypot(topo["seg_mid"][longest, 0], topo["seg_mid"][longest, 2]) <= 1.0]
    longest = central if len(central) >= 3 else longest
    n_long = len(longest)
    h = _hash01(np.int64(event) * 8191 + np.arange(7))
    mids = topo["seg_mid"][longest]
    chosen = [int(h[0] * n_long)]
    while len(chosen) < 3:
        apart = np.min(np.sum(np.square(mids[:, None, :] - mids[None, chosen, :]), axis=2), axis=1)
        chosen.append(int(np.argmax(apart)))
    q = np.linspace(0.0, 1.0, 120, dtype=np.float32)
    runs = []
    weight = np.zeros((3, len(p)), dtype=np.float32)
    delay = np.zeros((3, len(p)), dtype=np.float32)
    rows = np.arange(len(p))
    for j in range(3):
        run = _place(topo, int(longest[chosen[j]]), float(h[1 + 2 * j]), float(h[2 + 2 * j]), want)
        s0, _, start, dirn, travel = run
        seconds = _SHOT_SECONDS * max(travel, 1.0) / want  # every light flies at the same speed
        runs.append((*run, seconds))
        pos = p[s0 + np.rint(start + dirn * travel * q).astype(np.intp)]
        dh2 = np.square(p[:, None, 0] - pos[None, :, 0]) + np.square(p[:, None, 2] - pos[None, :, 2])
        drop = pos[None, :, 1] - p[:, None, 1]
        reach = np.exp(-dh2 / 0.08**2 - np.square(drop / np.where(drop > 0.0, 0.40, 0.06)))
        best = np.argmax(reach, axis=1)
        weight[j] = reach[rows, best]
        delay[j] = q[best] * seconds + np.maximum(drop[rows, best], 0.0) / _FALL_SPEED
    return {"runs": runs, "weight": weight, "delay": delay}


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Pixie Dust onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    level = 0.35 + 0.95 * float(np.clip(params.get("landscape", DEFAULTS["landscape"]), 0.0, 1.5))
    fairy_ctrl = float(np.clip(params.get("fairies", DEFAULTS["fairies"]), 0.0, 1.5))
    dust_ctrl = float(np.clip(params.get("dust", DEFAULTS["dust"]), 0.0, 1.5))
    pinned = float(np.clip(params.get("magic", DEFAULTS["magic"]), 0.0, 1.0))
    t64 = float(t) * max(0.0, float(params.get("speed", 1.0)))

    state = getattr(ctx, "state", None) if ctx is not None else None
    if state is None:
        state = {}
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
    topo = state.get(_STATE_KEY)
    if topo is None or topo["key"] != key:
        topo = _build_topology(pts, key)
        state[_STATE_KEY] = topo
    p: np.ndarray = topo["p"]
    d: np.ndarray = topo["d"]
    theta: np.ndarray = topo["theta"]
    axis: np.ndarray = topo["axis"]

    g = math.fmod(t64, _GRAND_SECONDS)
    event = int(t64 // _GRAND_SECONDS)
    magic = pinned if pinned > 0.015 else _magic(g)
    since = g - _CLIMAX  # seconds since the first white light launched

    # ── 1. Landscape: a ring of deep colour in shells that flow outward, lit by swirling arcs ──
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, glimmer = params.get("_music_tail", (0.0, 0.0, 0.0))
    turn = math.fmod(t64 * _TWO_PI / _ARM_TURN_SECONDS, _TWO_PI)
    turn += 0.65 * swell
    arc_phase = (
        d * np.float32(_TWO_PI / _ARC_LEN)
        + 0.9 * axis * np.sin(2.0 * theta + 3.0 * d - np.float32(turn))
        - np.float32(math.fmod(t64 * _TWO_PI * _ARC_SPEED / _ARC_LEN, _TWO_PI))
    )
    arc_phase -= np.float32(0.95 * beat)
    # Arcs unfurl from the foot of the spiral toward the outer strands.
    if echo != beat:
        arc_phase += np.float32(0.72 * (beat - echo)) * _smoothstep(0.15, 1.45, d)
    arc = _smoothstep(0.12, 0.88, 0.5 + 0.5 * np.cos(arc_phase))
    glints = _mod2pi(t64, _F_SHIMMER)
    glints[0] += np.float32(0.60 * treble)
    glints[1] -= np.float32(0.48 * glimmer)
    shimmer = np.prod(np.sin(p @ _K_SHIMMER.T + glints[None, :]), axis=1)
    lum = (np.float32(_GLOW_FLOOR) + np.float32(1.0 - _GLOW_FLOOR) * arc) * (1.0 + 0.18 * shimmer)
    swirl = axis * np.sin(theta + 2.0 * d - np.float32(math.fmod(1.7 * turn, _TWO_PI)))
    ring_pos = np.float32(math.fmod(t64 / _ROUND_SECONDS, 1.0) + _HUE_OFFSET) - np.float32(_HUE_K) * d - np.float32(_HUE_TILT) * p[:, 1]
    ring_pos += np.float32(_HUE_SWIRL) * swirl + 0.06 * arc  # a crest leans toward the next colour
    # The third purple: the whole venue turns violet and holds its breath for the white
    # lights, then glows as the bloom of stars spreads.
    spread = np.float32(since) - d / np.float32(_BLOOM_SPEED)  # a wave that leaves the heart after the white lights
    violet = np.float32(_smoothstep(-6.0, -2.0, since)) * (1.0 - _smoothstep(3.5, 5.5, spread))
    # Behind the wave the landscape comes back as burgundy and dark green only, in slanted
    # bands, before the round flows on.
    homecoming = _smoothstep(4.0, 6.0, spread) * (1.0 - _smoothstep(12.0, 18.0, spread))
    drift = np.float32(math.fmod(t64 * 0.25, _TWO_PI))
    bands = 0.5 + 0.5 * np.sin(np.float32(_TWO_PI * 1.5) * (np.float32(_HUE_K) * d + np.float32(_HUE_TILT) * p[:, 1]) - drift)
    two_tone = np.float32(_RING_BURGUNDY) + np.float32(_RING_GREEN - _RING_BURGUNDY) * _smoothstep(0.38, 0.56, bands)
    hush = float(_smoothstep(-4.0, -0.5, since) * (1.0 - _smoothstep(3.3, 5.0, since)))
    glow = float(_smoothstep(3.5, 6.0, since) * (1.0 - _smoothstep(9.0, 20.0, since)))
    lum *= np.float32(level * (1.0 - 0.5 * hush + 0.2 * glow))

    head = np.zeros(n, dtype=np.float32)  # the white of a fairy or a white light
    aura = np.zeros(n, dtype=np.float32)  # the colour a white light brightens around it
    tail = np.zeros(n, dtype=np.float32)  # the silver tail of a white light
    fast = np.zeros(n, dtype=np.float32)  # dust that glitters
    trail = np.zeros(n, dtype=np.float32)  # the denser glitter right behind a fairy
    slow = np.zeros(n, dtype=np.float32)  # dust that twinkles like stars

    # ── 2. Fairies: a white head races along a strand and leaves a trail of glitter ──────────
    gain = np.float32(min(1.0, 1.25 * fairy_ctrl))
    bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    quiet = float(_smoothstep(-4.0, -1.0, since) * (1.0 - _smoothstep(4.5, 7.0, since)))  # only the white lights fly
    present = _smoothstep(0.0, 0.16, np.float32(magic + 0.08) - _WAKE_AT) * gain * np.float32(1.0 - quiet)
    total_leds = int(topo["seg_cum"][-1])
    for i in np.flatnonzero(present > 0.01):
        x = t64 / _FLIGHT[i] + _FLIGHT_OFFSET[i]
        flight = math.floor(x)
        f = x - flight
        h = _hash01(np.int64(flight) * 8191 + int(i) * 131 + np.arange(3))
        seg = min(int(np.searchsorted(topo["seg_cum"], h[0] * total_leds, side="right")), len(topo["seg_cum"]) - 1)
        s0, length, start, dirn, travel = _place(topo, seg, float(h[1]), float(h[2]), _FAIRY_SPEED * 0.85 * _FLIGHT[i] / topo["pitch"])
        shown = present[i] * np.float32(_smoothstep(0.0, 0.08, f) * (1.0 - _smoothstep(0.85, 1.0, f)))
        flown = travel * float(_smoothstep(0.0, 0.85, f))  # she darts off, slows and hovers
        behind = flown - (np.arange(length, dtype=np.float32) - np.float32(start)) * np.float32(dirn)  # LEDs behind her
        sl = slice(s0, s0 + length)
        head[sl] += shown * _bell(np.square(behind), np.float32(_FAIRY_HEAD**2))
        wake_w = np.sqrt(np.clip(1.0 - behind / np.float32(_FAIRY_TRAIL * (1.0 + 0.8 * treble)), 0.0, 1.0))
        trail[sl] += shown * wake_w * ((behind > 0.0) & (behind <= flown))
        at = p[s0 + int(np.clip(round(start + dirn * flown), 0, length - 1))]
        off = p - at[None, :]
        # Pixie dust showers from her onto the lights below.
        under = _bell(np.square(off[:, 0]) + np.square(off[:, 2]), np.float32(_DUST_R**2)) * _bell(np.square(off[:, 1]), np.float32(_DUST_DROP**2))
        fast += 0.35 * shown * under * (off[:, 1] < 0.0)

    # ── 3. Every third purple: three white comets shoot through and their dust pours down ────
    if -5.0 < since < 2.0 * _SHOT_GAP + _SHOT_SECONDS + 40.0 and fairy_ctrl > 0.01:
        wake = state.get(_WAKE_KEY)
        if wake is None or wake["key"] != (key, event):
            wake = {"key": (key, event), **_build_wake(topo, event)}
            state[_WAKE_KEY] = wake
        for j in range(3):
            age = since - j * _SHOT_GAP
            if age <= 0.0:
                continue
            s0, length, start, dirn, travel, seconds = wake["runs"][j]
            flown = travel * age / seconds
            if age < seconds + 5.0 * _SHOT_AFTERGLOW:
                along = (np.arange(length, dtype=np.float32) - np.float32(start)) * np.float32(dirn)
                behind = np.float32(flown) - along
                on_path = gain * ((along >= 0.0) & (along <= travel))
                sl = slice(s0, s0 + length)
                head[sl] += on_path * _bell(np.square(behind), np.float32(_SHOT_HEAD**2))
                streak = np.power(np.clip(1.0 - behind / np.float32(_SHOT_TAIL * (1.0 + 0.10 * bass)), 0.0, 1.0), 1.3)
                # The whole route stays drawn as a fading silver line after the head has passed.
                passed = np.maximum(behind, 0.0) * np.float32(seconds / max(travel, 1.0))  # seconds ago
                streak = np.maximum(streak, 0.22 * np.exp(-passed / np.float32(_SHOT_AFTERGLOW)))
                tail[sl] = np.maximum(tail[sl], on_path * streak * (behind > 0.0))
                if flown <= travel:
                    at = p[s0 + int(np.clip(round(start + dirn * flown), 0, length - 1))]
                    aura += 0.5 * gain * _bell(np.sum(np.square(p - at[None, :]), axis=1), np.float32(_SHOT_AURA_R**2))
            x = np.float32(age) - wake["delay"][j]
            settled = wake["weight"][j] * gain * np.exp(-np.maximum(x, 0.0) / np.float32(_WAKE_LIFE))
            trail += settled * _smoothstep(0.0, 0.3, x) * (1.0 - _smoothstep(1.5, 3.0, x))
            slow += settled * _smoothstep(1.5, 3.0, x)

    # ── 4. Silver stars: they gather in drifting patches, and bloom after the white lights ───
    patch = _smoothstep(-0.10, 0.60, np.prod(np.sin(p @ _K_PATCH.T + _mod2pi(t64, _F_PATCH)[None, :]), axis=1))
    bloom = _smoothstep(3.3, 4.8, spread) * (1.0 - 0.75 * _smoothstep(4.8, 8.0, spread)) * (1.0 - _smoothstep(11.0, 28.0, spread))
    # led_u spreads the stars over the lights. Everyday stars stay dimmer than a fairy.
    everyday = np.float32(0.55 * (1.0 - 0.85 * quiet)) * np.clip((np.float32(0.30 + 0.50 * magic) * patch - topo["led_u"]) * 12.0, 0.0, 1.0)
    slow += np.clip((bloom - topo["led_u"]) * 12.0, 0.0, 1.0)

    # ── 5. Compose: colour first, then white and silver cover what lies behind ───────────────
    touch = np.minimum(aura, 1.5)  # where a white light flies, the colour brightens and leans to the next one
    base = _ring(ring_pos + 0.03 * touch)
    base = base * (1.0 - homecoming)[:, None] + _ring(two_tone) * homecoming[:, None]
    # The violet has depth: purple on the arcs, indigo between them.
    base = base * (1.0 - violet)[:, None] + (_PALETTE[-1][None, :] + (_PALETTE[0] - _PALETTE[-1])[None, :] * arc[:, None]) * violet[:, None]
    rgb = base * (lum * (1.0 + 0.5 * touch))[:, None]
    silver = np.zeros(n, dtype=np.float32)  # dust: white or silver
    star = np.zeros(n, dtype=np.float32)  # everyday stars: lilac or ice blue
    if dust_ctrl > 0.01:
        idx = np.flatnonzero(fast > 0.02)
        if len(idx) > 0:
            twinkle = _sparkle(t64, topo["fast_rate"][idx], topo["phase"][idx], topo["seed"][idx], 0.20)
            silver[idx] = np.minimum(fast[idx], 1.0) * twinkle
        idx = np.flatnonzero(trail > 0.02)
        if len(idx) > 0:
            twinkle = _sparkle(t64, topo["fast_rate"][idx], topo["phase"][idx], topo["seed"][idx] + 2 * n, 0.20, keep=0.65)
            silver[idx] += np.minimum(trail[idx] * np.float32(1.0 + 0.09 * mid), 1.0) * twinkle
        idx = np.flatnonzero(slow + everyday > 0.02)
        if len(idx) > 0:
            twinkle = _sparkle(t64, topo["slow_rate"][idx], topo["phase"][idx], topo["seed"][idx] + n, 0.22)
            silver[idx] += np.minimum(slow[idx], 1.0) * twinkle
            star[idx] = everyday[idx] * twinkle
    amount = np.float32(min(1.0, 1.4 * dust_ctrl))
    white = np.minimum(head, 1.0)
    silver = np.minimum(silver * amount + tail, 1.0)
    star *= amount
    total = np.maximum(white + silver + star, np.float32(1e-4))[:, None]
    tint = topo["tint"]
    sparkle_rgb = (
        _WHITE[None, :] * white[:, None]
        + np.where(tint, _SILVER[None, :], _WHITE[None, :]) * silver[:, None]
        + np.where(tint, _LILAC[None, :], _ICE[None, :]) * star[:, None]
    ) / total
    cover = np.minimum(total, 1.0)
    rgb = rgb * (1.0 - cover) + sparkle_rgb * cover

    # ── 6. Dense-cluster damping, hue-preserving contrast and a smooth dark floor ────────────
    rgb *= topo["density_gain"][:, None]
    peak = np.maximum(rgb.max(axis=1, keepdims=True), np.float32(1e-4))
    v = np.minimum(peak, np.float32(1.0))
    rgb *= (np.float32(0.45) * v + np.float32(0.55) * _smoothstep(0.04, 0.90, v)) / peak
    out = np.maximum(rgb, np.float32(0.0)) * np.float32(255.0)
    u_low = np.clip((out - np.float32(2.4)) * np.float32(0.32), 0.0, 1.0)
    out *= np.where(out < np.float32(5.5), u_low * u_low * (3.0 - 2.0 * u_low), np.float32(1.0))

    if as_f32:
        return np.clip(out, 0.0, 255.0).astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
