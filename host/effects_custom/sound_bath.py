"""Sound Bath — the venue rings like a struck singing bowl and two gongs, seen as a rainbow.

Every tone below was measured from a guided meditation recording: a singing bowl that
rings under the voice, then a long gong bath.

Physical model (all fields are continuous world-space 3D, no controller names):
  - Colour is one ordered rainbow of nested bowls: the hue runs through the spectrum with
    distance from the singing bowl at the foot of the venue and flows slowly outward.
  - Brightness is the sound. Each measured tone is a wave of shells around its instrument,
    and the light is the power of the summed tones, |sum(A_i * exp(i * w_i * t))|^2. Close
    tones beat, so the glow passes from one region to the next.
  - The high tones travel outward as luminous arcs with dim nodes between them. The low
    tones stand still and swell the arcs brighter and dimmer.
  - Each tone is one mode of its instrument, with lobes that turn slowly around a vertical
    axis. Every lobed mode has a node on its axis: a still column inside the whirlpool.
  - A mallet stroke sends one narrow ring out from the instrument. The ring pushes the colours
    outward as it passes, so its crest is a bright band of the neighbouring colour.
  - Four passages drift for ever: Bowl, Gong Rising (with glints on the crests), Deep Gong,
    and a Single Tone as plain gliding arcs.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

NAME = "Sound Bath"
DESCRIPTION = (
    "A singing bowl and two gongs ring through the venue as nested bowls of rainbow light: "
    "the glow beats between close tones, and each mallet stroke rolls a bright crest outward."
)
DEFAULTS = {
    "speed": 1.0,
    "beat": 0.8,
    "strike": 0.7,
    "shimmer": 0.6,
    "passage": 0.0,
}

_TWO_PI = 2.0 * math.pi
_PASSAGE_SECONDS = 150.0
_STROKE_SECONDS = 10.6  # median gap between mallet strokes in the recording
_STATE_KEY = "sound_bath_topo"

# Measured tones: (group, pitch in Hz, instrument). Groups beat inside themselves:
# 0 bowl low pair, 1 bowl high pair, 2 gong fundamentals, 3 gong upper cluster.
# Instruments: 0 bowl, 1 gong A, 2 gong B.
_TONES = (
    (0, 121.00, 0),
    (0, 123.00, 0),
    (1, 354.00, 0),
    (1, 355.75, 0),
    (2, 70.60, 2),
    (2, 76.25, 1),
    (3, 189.10, 1),
    (3, 191.60, 1),
    (3, 196.10, 1),
    (3, 212.20, 1),
    (3, 212.50, 2),  # third harmonic of gong B
)
_N_GROUPS = 4
# An LED may cross its full range in about half a second, so a full-depth throb must stay
# under about 0.2 Hz. The bowl beats (2.0 and 1.75 Hz) run at one tenth and the gong beats
# (2.5 to 23 Hz) at one fortieth. Each instrument keeps the ratios between its beats.
_GROUP_RATE = np.array([0.1, 0.1, 0.025, 0.025], dtype=np.float64)
_POWER_GAIN = 2.0  # a lobed shell has a mean square of 1/4, so this centres the power on 1/2
_AXIS_RADIUS = 0.30  # lobed modes fade to a node on their axis over this radius

_GROUP = np.array([tone[0] for tone in _TONES])
_HZ = np.array([tone[1] for tone in _TONES], dtype=np.float64)
_INSTRUMENT = np.array([tone[2] for tone in _TONES])
_ONEHOT = (_GROUP[:, None] == np.arange(_N_GROUPS)[None, :]).astype(np.float32)
_GROUP_LOW_HZ = np.array([_HZ[_GROUP == g].min() for g in range(_N_GROUPS)])
# Phase rate of each tone against the lowest tone of its group, in rad/s.
_BEAT_RAD = _TWO_PI * (_HZ - _GROUP_LOW_HZ[_GROUP]) * _GROUP_RATE[_GROUP]
# Shell size follows pitch, compressed so the finest shell still reads on a sparse strand.
# Power bands repeat every half wavelength: one scale-free unit for the 70.6 Hz tone and
# about 0.4 for the 355 Hz tone.
_K = (math.pi * (_HZ / 70.6) ** 0.6).astype(np.float32)
# How much each tone joins the beating. The two 212 Hz tones beat against the rest of the
# cluster near 0.5 Hz even when slowed, so they mostly add steady power.
_COHERENCE = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.3, 0.3], dtype=np.float32)
# Shell phase of each tone at its instrument.
_SHELL_PHASE = np.array(
    [math.pi / 2, math.pi / 2, math.pi / 2, math.pi / 2, 0.3, 1.1, 2.0, 4.4, 0.7, 3.1, 5.2], dtype=np.float32
)
# Each tone is one mode of its instrument, with n lobes around the vertical axis. The bowl
# pairs are the cos and sin of one mode (n = 1 low, n = 2 high). Every gong partial has its
# own lobe pattern, so a beat between two partials moves between sectors instead of
# pulsing the whole venue. Lobe counts stay low so a sector spans several strands.
_LOBES = np.array([1, 1, 2, 2, 0, 1, 1, 2, 1, 2, 0], dtype=np.float32)
_LOBE_PHASE = np.array(
    [0.0, math.pi / 2, 0.0, math.pi / 2, 0.0, 0.6, 0.0, 1.0, 2.2, 2.6, 4.0], dtype=np.float32
)
# Each instrument's lobe pattern turns once in 100, 150 and 210 seconds.
_TURN_RAD = _TWO_PI / np.array([100.0, -150.0, 210.0], dtype=np.float64)

# Instrument centres in scale-free coordinates (y is up), each on a slow ellipse so the shells
# breathe. The bowl sits just under the middle of the venue, so its arcs curve around a
# place the viewer can point at. Gong A hangs above it and gong B lies below.
_CENTER = np.array([(0.0, -0.50, 0.0), (0.0, 0.85, 0.0), (0.0, -0.80, 0.0)], dtype=np.float32)
_ORBIT_A = np.array([(0.08, 0.0, 0.0), (0.10, 0.06, 0.0), (0.0, 0.06, 0.10)], dtype=np.float32)
_ORBIT_B = np.array([(0.0, 0.05, 0.08), (0.0, 0.0, 0.10), (0.10, 0.0, 0.0)], dtype=np.float32)
_ORBIT_RAD = _TWO_PI / np.array([140.0, 190.0, -260.0], dtype=np.float64)
_ORBIT_PHASE = np.array([0.0, 1.7, 3.9], dtype=np.float64)

# Tone amplitudes per passage, in _TONES order.
_PASSAGE_AMPS = np.array(
    [
        [1.0, 1.0, 0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 0 Bowl
        [0.0, 0.0, 0.0, 0.0, 0.8, 1.0, 0.7, 0.6, 0.9, 1.0, 0.3],  # 1 Gong Rising
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.8],  # 2 Deep Gong
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 3 Single Tone
    ],
    dtype=np.float32,
)
# Scalars per passage: level, mallet strokes, glints.
_PASSAGE_SCALARS = np.array(
    [[0.85, 0.45, 0.35], [1.00, 1.0, 1.0], [0.95, 1.0, 0.25], [0.85, 0.0, 0.0]], dtype=np.float32
)
# The high group of a passage (bowl high pair or gong cluster) draws the arcs: luminous shells
# with thin dark nodes that travel outward at _RIPPLE_SPEED scale-free units per second. The
# low group (bowl low pair or gong fundamentals) stands still and swells the arcs between
# _SWELL_FLOOR and full brightness. The nodes keep a dim glow of _GLOW_FLOOR, so every
# strand stays whole.
_LOW_GROUPS = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
_SWELL_FLOOR = 0.35
_GLOW_FLOOR = 0.22
_RIPPLE_SPEED = 0.045
_TRAVEL_RAD = -(math.pi * (_HZ / 70.6) ** 0.6) * _RIPPLE_SPEED * (1.0 - _LOW_GROUPS[_GROUP])
_BODY_LO, _BODY_HI = 0.02, 0.50

# Rainbow in linear light (controllers show realtime data without gamma correction), from
# red through gold, emerald, aqua, blue and violet to magenta. The hue runs once through
# it per _HUE_SPAN units of distance from the bowl and flows outward once per _HUE_SECONDS.
_PALETTE = np.array(
    [
        (1.00, 0.00, 0.00), (1.00, 0.15, 0.00), (1.00, 0.45, 0.00), (1.00, 0.85, 0.00),
        (0.50, 1.00, 0.00), (0.00, 1.00, 0.10), (0.00, 1.00, 0.55), (0.00, 0.55, 1.00),
        (0.00, 0.12, 1.00), (0.25, 0.00, 1.00), (0.60, 0.00, 1.00), (1.00, 0.00, 0.60),
    ],
    dtype=np.float32,
)
_HUE_SPAN = 0.85
_HUE_FLAT = np.array([0.6, 1.0, 0.6], dtype=np.float32)  # hue bands lie flatter than the arcs
_HUE_SECONDS = 40.0
_RING_PUSH = 0.25  # how far a stroke ring pushes the hue outward, in turns of the wheel
_RING_SPEED = 0.18  # scale-free units per second: a crest takes about four seconds to cross a tree
_RING_WIDTH = 0.10
_TINT = 0.35  # how far a glint lightens its own hue toward white


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    u = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _mod2pi(t64: float, rates64: np.ndarray, offsets64: np.ndarray | float = 0.0) -> np.ndarray:
    """Reduce phases modulo 2*pi in float64 so months of uptime lose no precision."""
    return np.mod(t64 * rates64 + offsets64, _TWO_PI).astype(np.float32)


def _rainbow(hue: np.ndarray) -> np.ndarray:
    """Look the hue (in turns) up in the palette, blending between neighbour stops."""
    x = np.mod(hue, 1.0) * np.float32(len(_PALETTE))
    i = np.minimum(x.astype(np.intp), len(_PALETTE) - 1)
    f = (x - i)[:, None]
    return _PALETTE[i] * (1.0 - f) + _PALETTE[(i + 1) % len(_PALETTE)] * f


def _hash01(m: float, salt: float) -> float:
    """Deterministic value in [0, 1) for stroke number m."""
    return math.modf(math.sin(math.fmod(m, 100003.0) * 12.9898 + salt * 78.233) * 43758.5453)[0] % 1.0


def _build_topology(pts: np.ndarray, key: bytes) -> dict[str, Any]:
    """Precompute scale-free coordinates, dense-cluster damping and the shimmer set."""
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

    rng = np.random.default_rng(20261206)
    idxs = np.flatnonzero(rng.random(n) < 0.14)
    return {
        "key": key,
        "p": p,
        "density_gain": density_gain,
        "shimmer_idxs": idxs,
        "shimmer_rad": (_TWO_PI * rng.uniform(0.5, 1.1, size=len(idxs))).astype(np.float64),
        "shimmer_phase": rng.uniform(0.0, _TWO_PI, size=len(idxs)).astype(np.float64),
    }


def _passage(t64: float, pinned: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the blended tone amplitudes and scalars for the current passage."""
    n_p = len(_PASSAGE_AMPS)
    if pinned > 0.015:
        pos = ((pinned - 0.015) / 0.985) * (n_p - 1)
    else:
        pos = (t64 / _PASSAGE_SECONDS + 0.3) % float(n_p)
    i0 = int(math.floor(pos)) % n_p
    i1 = (i0 + 1) % n_p
    w = 0.5 - 0.5 * math.cos(math.pi * (pos - math.floor(pos)))
    w = np.float32(0.5 - 0.5 * math.cos(math.pi * w))
    amps = _PASSAGE_AMPS[i0] * (1.0 - w) + _PASSAGE_AMPS[i1] * w
    scalars = _PASSAGE_SCALARS[i0] * (1.0 - w) + _PASSAGE_SCALARS[i1] * w
    return amps, scalars


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Sound Bath onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    beat = float(np.clip(params.get("beat", DEFAULTS["beat"]), 0.0, 1.0))
    strike_ctrl = float(np.clip(params.get("strike", DEFAULTS["strike"]), 0.0, 1.5))
    shimmer_ctrl = float(np.clip(params.get("shimmer", DEFAULTS["shimmer"]), 0.0, 1.5))
    pinned = float(np.clip(params.get("passage", DEFAULTS["passage"]), 0.0, 1.0))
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

    amps, (level, strike_w, shimmer_w) = _passage(t64, pinned)

    # ── 1. Shells: one amplitude field per tone, centred on its instrument ───────────────────
    orbit = _mod2pi(t64, _ORBIT_RAD, _ORBIT_PHASE)
    centers = _CENTER + _ORBIT_A * np.cos(orbit)[:, None] + _ORBIT_B * np.sin(orbit)[:, None]
    rel = p[:, None, :] - centers[None, :, :]
    pulse, drift, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    dist = np.sqrt(np.sum(rel * rel, axis=2))
    # The bowl leads the two gongs, then their shared colour follows the sound.
    dist -= np.float32(0.09 * pulse)
    dist[:, 1] += np.float32(0.035 * (pulse - echo))
    dist[:, 2] += np.float32(0.070 * (pulse - echo))
    field = np.cos(dist[:, _INSTRUMENT] * _K[None, :] + (_SHELL_PHASE + _mod2pi(t64, _TRAVEL_RAD))[None, :])
    theta = np.arctan2(rel[:, :, 2], rel[:, :, 0]) + _mod2pi(t64, _TURN_RAD)[None, :]
    theta += np.float32(0.35 * drift + 0.12 * treble)
    axis = _smoothstep(0.0, _AXIS_RADIUS, np.hypot(rel[:, :, 0], rel[:, :, 2]))
    lobes = np.cos(theta[:, _INSTRUMENT] * _LOBES[None, :] + _LOBE_PHASE[None, :])
    field *= np.where(_LOBES[None, :] > 0, lobes * axis[:, _INSTRUMENT], np.float32(1.0))

    # ── 2. Power of the summed tones per group: the beats come from the cross terms ──────────
    phase = _mod2pi(t64, _BEAT_RAD)
    coh = _COHERENCE * np.float32(math.sqrt(beat))
    re = field @ (_ONEHOT * (coh * amps * np.cos(phase))[:, None])
    im = field @ (_ONEHOT * (coh * amps * np.sin(phase))[:, None])
    amp2 = amps * amps
    field2 = field * field
    loose = field2 @ (_ONEHOT * (amp2 * (1.0 - coh * coh))[:, None])
    total = amp2 @ _ONEHOT
    power = (re * re + im * im + loose) * (_POWER_GAIN / (total + 1e-6))
    body = _smoothstep(_BODY_LO, _BODY_HI, power)
    present = _smoothstep(0.0, 0.5, total)
    w_low, w_high = present * _LOW_GROUPS, present * (1.0 - _LOW_GROUPS)
    swell = body @ (w_low / (float(w_low.sum()) + 1e-6))
    arcs = body @ (w_high / (float(w_high.sum()) + 1e-6))
    p_low = float(w_low.max())
    lum = (1.0 - np.float32(float(w_high.max())) * (1.0 - arcs)) * (1.0 - np.float32(p_low * (1.0 - _SWELL_FLOOR)) * (1.0 - swell))
    lum = np.float32(_GLOW_FLOOR) + np.float32(1.0 - _GLOW_FLOOR) * lum

    # ── 3. Mallet strokes: a level lift and one narrow ring out from the sounding instruments ─
    lift = 0.0
    ring = np.zeros(n, dtype=np.float32)
    wake = np.zeros(n, dtype=np.float32)
    stroke = strike_ctrl * float(strike_w)
    if stroke > 0.01:
        bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
        ring_width = _RING_WIDTH * (1.0 + 0.1 * bass)
        energy = np.bincount(_INSTRUMENT, weights=amp2, minlength=3)
        energy = (energy / (float(energy.max()) + 1e-6)).astype(np.float32)
        slot = math.floor(t64 / _STROKE_SECONDS)
        for m in (slot, slot - 1.0, slot - 2.0):
            age = t64 - (m + 0.35 * _hash01(m, 1.0)) * _STROKE_SECONDS
            if age <= 0.0:
                continue
            attack = float(_smoothstep(0.0, 0.8, age))
            lift += attack * math.exp(-age / 5.0)
            gap = dist - np.float32(_RING_SPEED * age)
            fade = np.float32(attack * math.exp(-age / 9.0))
            ring += (np.exp(-np.square(gap / ring_width)) @ energy) * fade
            wake += (np.exp(-np.square((gap + 0.25) / (0.35 + 0.03 * mid))) @ energy) * fade  # just behind the crest
        lum = lum * np.float32(1.0 - 0.32 * stroke + 0.20 * stroke * lift) + np.float32(stroke) * ring * (0.90 + 1.60 * lum)

    # ── 4. Colour: one rainbow of nested bowls. A ring pushes the hue outward along its crest ──
    flow = math.fmod(t64 / _HUE_SECONDS, 1.0)
    hue_dist = np.sqrt(np.sum(np.square(rel[:, 0, :] * _HUE_FLAT), axis=1))
    hue_dist -= np.float32(0.04 * pulse + 0.025 * echo)
    rgb = _rainbow(hue_dist / np.float32(_HUE_SPAN) - np.float32(flow) - np.float32(_RING_PUSH * stroke) * np.minimum(ring, 1.0))
    rgb *= np.minimum(lum, np.float32(1.0))[:, None]
    rgb *= np.float32(level)

    # ── 5. Glints: crests twinkle to full brightness and a lighter tint in a ring's wake ─────
    idxs: np.ndarray = topo["shimmer_idxs"]
    shimmer = shimmer_ctrl * float(shimmer_w)
    if shimmer > 0.01 and len(idxs) > 0:
        tw = 0.5 + 0.5 * np.sin(_mod2pi(t64, topo["shimmer_rad"], topo["shimmer_phase"]))
        crest = _smoothstep(0.45, 0.90, lum[idxs])
        s = tw * tw * crest * np.float32(min(1.0, 1.5 * shimmer)) * np.clip(0.30 + 0.40 * lift + 0.90 * wake[idxs], 0.0, 1.0)
        rgb[idxs] *= (1.0 + s * (1.0 / np.maximum(lum[idxs], np.float32(0.45)) - 1.0))[:, None]
        rgb[idxs] += (np.float32(level) - rgb[idxs]) * (np.float32(_TINT) * s)[:, None]

    # ── 6. Dense-cluster damping, hue-preserving contrast and a smooth dark floor ────────────
    rgb *= topo["density_gain"][:, None]
    peak = np.maximum(rgb.max(axis=1, keepdims=True), np.float32(1e-4))
    v = np.minimum(peak, np.float32(1.0))
    rgb *= (np.float32(0.15) * v + np.float32(0.85) * _smoothstep(0.08, 0.86, v)) / peak
    out = np.maximum(rgb, np.float32(0.0)) * np.float32(255.0)
    u_low = np.clip((out - np.float32(2.4)) * np.float32(0.32), 0.0, 1.0)
    out *= np.where(out < np.float32(5.5), u_low * u_low * (3.0 - 2.0 * u_low), np.float32(1.0))

    if as_f32:
        return np.clip(out, 0.0, 255.0).astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
