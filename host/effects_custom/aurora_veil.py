"""Aurora Veil: the venue under one aurora that never repeats.

One scalar field drives the whole picture: the height of the curtain's lower hem, a nearly flat
surface that tilts, folds and drifts upward. Brightness and hue depend on height above the hem only,
and nothing has a hard edge: a soft lower border in an accent hue, a pale bright core, then a long
tail that fades upward and turns through a third hue into the night colour. Every LED stays lit.

Colour comes from a small colour engine, not a list of palettes. Hues are angles in OKLab, so equal
steps look equal and tints keep their hue. The core hue turns round the whole wheel, and every 53 s a
new harmony scheme (analogous, split-complementary, complementary, triadic) sets where the border
and the tail sit against it. Dark tones take cool hues and the night is always deep blue to magenta. Hues only ever rotate, so no change passes through grey, and
bright hues are driven lower so that every hue looks about equally light.

Over that field:
  * Breathing arcs and rays: each arc swells and fades on its own phase, and travelling rays make
    neighbouring strands flare and dim.
  * Glitter: single LEDs inside the bright core flare toward white.
  * Shooting stars: a comet runs one controller's wire end to end. Now and then every wire gets one.
  * Breakup: a hush, then light climbs every strand behind a front that crosses the venue and holds
    as three zones in the three hues of the scheme, with pale rims that keep rolling.

Nothing cycles. Folds use irrational frequency ratios, events and schemes come from a hash of an
unbounded slot counter, and the clock starts from wall time so a restart does not replay the opening.
Output values are linear light (the controllers run with gamma correction off).
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from typing import Any

import numpy as np

NAME = "Aurora Veil"
DESCRIPTION = (
    "A living aurora over the whole venue: soft curtains of light climb through every strand, breathe and "
    "fade, and their colours keep turning through harmony schemes built in a perceptual colour space. "
    "Shooting stars run the wires, and now and then the sky breaks open. No evening ever repeats."
)
DEFAULTS = {
    "speed": 1.0,
    "drama": 0.7,
    "jewels": 0.6,
    "palette": 0.0,
}

_TWO_PI = 2.0 * math.pi
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_STATE_KEY = "aurora_veil_topo"
_CLOCK_KEY = "aurora_veil_clock"
_PAL_KEY = "aurora_veil_palette"
_T0_ENV = "AURORA_VEIL_T0"  # pins the clock start so previews and tests are repeatable

# Slot lengths in seconds. Their ratios are irrational, so the three schedules never line up twice.
_SCHEME_S = 53.0  # one harmony scheme
_HUE_S = 419.0  # one turn of the core hue round the wheel
_BREAK_S = 257.0
_TRACE_S = 97.0 * _PHI
_RISE_S = 20.0  # one arc spacing of upward drift

# The folds give the hem a slow rolling surface: the band sits up to a fifth of an arc higher or
# lower from strand to strand, so it reads as a draped curtain and not a level stripe. One arc
# spans the whole scene height, which keeps the folds from turning into confetti.
_K_FOLD = np.array([[2.6, 0.9], [-1.4, 2.0]], dtype=np.float32)
_W_FOLD = np.array([0.26, -0.26 / _PHI], dtype=np.float64)
_O_FOLD = np.array([0.4, 1.9], dtype=np.float64)
_A_FOLD = np.array([0.14, 0.10], dtype=np.float32)
# Rays: how far the band reaches above its hem varies across the curtain as two travelling waves.
_K_RAY = np.array([[4.4, 1.3], [-2.9, 3.4]], dtype=np.float32)
_W_RAY = np.array([0.8, 0.8 / math.sqrt(3.0)], dtype=np.float64)

# Position inside one arc, 0 at the hem: soft lower border, pale bright core, long fading tail. The
# level is height above the night level and is zero at both ends, so one arc melts into the next.
_ARC_X = np.array([0.0, 0.07, 0.10, 0.13, 0.22, 0.45, 0.75, 1.0], dtype=np.float64)
_ARC_LEVEL = np.array([0.0, 0.85, 1.0, 1.0, 1.0, 0.50, 0.14, 0.0], dtype=np.float64)
_ARC_PALE = np.array([0.0, 0.3, 1.0, 0.25, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
_ARC_WHITE = np.array([0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)  # hides the hue step at 0.10
_ARC_TAIL = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0], dtype=np.float64)  # share of the tail hue offset
_NIGHT = 0.17
_LUT_X = np.linspace(0.0, 1.0, 2048)
_LVL = (np.interp(_LUT_X, _ARC_X, _ARC_LEVEL) * (1.0 - _NIGHT)).astype(np.float32)
_DARK = 1.0 - np.interp(_LUT_X, _ARC_X, _ARC_LEVEL)
_PAL = np.interp(_LUT_X, _ARC_X, _ARC_PALE)[:, None]
_WHT = np.interp(_LUT_X, _ARC_X, _ARC_WHITE)[:, None]
_TAIL = np.interp(_LUT_X, _ARC_X, _ARC_TAIL)
_BORDER = _LUT_X < 0.10
_TO_NIGHT = np.maximum(np.clip((_LUT_X - 0.75) / 0.25, 0.0, 1.0), 1.0 - np.clip(_LUT_X / 0.035, 0.0, 1.0))[:, None]
# Dark tones take cool hues: a dim yellow or orange reads as olive or brown. Where the light is dim,
# hues cross the yellow sector quickly and settle on orange-red or green.
_DIM_SHIFT = np.interp(np.arange(720) * 0.5, [0.0, 30.0, 92.0, 108.0, 170.0, 360.0], [0.0, 0.0, -27.0, 27.0, 0.0, 0.0])
# Breakup rays over full scene height: a short foot, a long body that brightens upward, a crown, with
# a pale rim on each of the two boundaries.
_RAY_STOPS = np.array([0.0, 0.12, 0.16, 0.20, 0.66, 0.70, 0.74, 1.0], dtype=np.float64)

# Harmony schemes: where the lower border and the tail sit against the core hue, in degrees of
# OKLab hue. The border is the small accent, the core and tail carry the picture.
_SCHEMES = np.array(
    [
        [-40.0, 40.0],  # analogous
        [150.0, -150.0],  # split-complementary: how a real aurora sets pink and violet on green
        [175.0, 35.0],  # complementary accent on an analogous tail
        [120.0, -120.0],  # triadic
        [-65.0, 65.0],  # wide analogous
    ]
)
_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(white: float, lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB.

    Each is the most saturated light the LEDs can make at that hue, mixed with `white` parts of white.
    Hues lighter than `lightness` are driven lower, so yellow and green do not outshine blue and red.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0) * (1.0 - white) + white
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.0, 0.84)
_PALE = _wheel(0.45, 0.93)


def _at_hue(table: np.ndarray, deg: Any) -> np.ndarray:
    """Colour of a hue angle (scalar or array), interpolated between table entries."""
    u = np.asarray(deg, dtype=np.float64) % 360.0 * 2.0
    i = np.floor(u).astype(np.intp)
    f = (u - i)[..., None]
    return table[i % 720] * (1.0 - f) + table[(i + 1) % 720] * f


def _palette(tt: float, pin_hue: float | None) -> dict[str, np.ndarray]:
    """This frame's colours: the arc table by position, and the role colours for the events."""
    k = math.floor(tt / _SCHEME_S)
    w = float(_ss(0.0, 14.0, tt - k * _SCHEME_S))
    prev, cur = (_SCHEMES[int(_h01("scheme", j) * len(_SCHEMES))] for j in (k - 1, k))
    fringe, tail = prev * (1.0 - w) + cur * w  # offsets rotate from one scheme to the next
    core = pin_hue if pin_hue is not None else 360.0 * math.fmod(tt / _HUE_S, 1.0) + 25.0 * _wob(tt, 173.0)
    hue = core + np.where(_BORDER, fringe, tail * _TAIL)
    hue += _DIM_SHIFT[(hue % 360.0 * 2.0).astype(np.intp) % 720] * _DARK
    # The night is always a deep blue, violet or magenta, the one nearest the end of the tail.
    d = (hue[-1] - 270.0 + 180.0) % 360.0 - 180.0
    night_hue = hue[-1] - d + 60.0 * math.sin(math.radians(d))
    deep = _at_hue(_VIVID, night_hue)
    night = deep * _NIGHT
    col = _at_hue(_VIVID, hue) * (1.0 - _PAL) + _at_hue(_PALE, hue) * _PAL
    col = col * (1.0 - _WHT) + _WHT
    # Both ends of the arc melt into the night colour. Both are dim there, so a plain mix is safe.
    col = col * (1.0 - _TO_NIGHT) + deep * _TO_NIGHT
    return {
        "col": col.astype(np.float32),
        "night": night.astype(np.float32),
        "core": _at_hue(_VIVID, core).astype(np.float32),
        "fringe": _at_hue(_VIVID, core + fringe).astype(np.float32),
        "tail": _at_hue(_VIVID, core + tail).astype(np.float32),
        "pale": _at_hue(_PALE, core).astype(np.float32),
    }


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _h01(tag: str, k: int) -> float:
    """Hash of a slot counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _vhash01(a: np.ndarray) -> np.ndarray:
    x = a.astype(np.uint32)
    x ^= x >> np.uint32(16)
    x *= np.uint32(0x7FEB352D)
    x ^= x >> np.uint32(15)
    x *= np.uint32(0x846CA68B)
    x ^= x >> np.uint32(16)
    return x.astype(np.float32) * np.float32(1.0 / 2.0**32)


def _wob(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Slow drift in [-1, 1], phase reduced in float64."""
    return math.sin(_TWO_PI * math.fmod(tt / period_s + offset, 1.0))


def _clock_start(state: dict[str, Any], t: float) -> float:
    pin = os.environ.get(_T0_ENV)
    if pin is not None:
        return float(pin)
    clock = state.get(_CLOCK_KEY)
    if clock is None or t < clock[1] - 1.0:  # first frame, or the engine clock restarted from zero
        clock = [time.time() - t, t]
        state[_CLOCK_KEY] = clock
    clock[1] = t
    return clock[0]


def _build_topology(pts: np.ndarray, cids: tuple[str, ...] | None, lidx: np.ndarray | None, key: bytes) -> dict[str, Any]:
    n = len(pts)
    lo = np.percentile(pts, 2.0, axis=0)
    hi = np.percentile(pts, 98.0, axis=0)
    xz = (pts[:, [0, 2]] - np.median(pts[:, [0, 2]], axis=0)).astype(np.float64)
    axis = np.array([1.0, 0.0])
    if n >= 3:
        evals, evecs = np.linalg.eigh(np.cov(xz.T))
        if np.isfinite(evals).all() and evals[-1] > 1e-12:
            axis = evecs[:, -1] * (1.0 if evecs[np.argmax(np.abs(evecs[:, -1])), -1] > 0 else -1.0)
    along = xz @ axis
    across = xz @ np.array([-axis[1], axis[0]])
    plan = float(np.percentile(along, 98.0) - np.percentile(along, 2.0))
    # Scene height is the unit. A flat scene borrows a share of its plan extent instead.
    scale = max(float(hi[1] - lo[1]), 0.15 * plan, 1e-3)
    h = np.clip((pts[:, 1] - lo[1]) / scale, -0.3, 1.3).astype(np.float32)
    s = (along / scale).astype(np.float32)
    r = (across / scale).astype(np.float32)
    s_lo, s_hi = float(np.percentile(s, 2.0)), float(np.percentile(s, 98.0))
    top = h >= np.percentile(h, 70.0)
    crown = np.array([np.median(s[top]), np.median(r[top])], dtype=np.float32)

    # Wire coordinate: LED index on its controller, so the tracing pen follows the real wiring.
    if cids is not None and lidx is not None:
        order: dict[str, int] = {}
        cnum = np.array([order.setdefault(c, len(order)) for c in cids], dtype=np.int64)
        wire = np.asarray(lidx, dtype=np.float32)
    else:
        cnum = np.zeros(n, dtype=np.int64)
        wire = np.arange(n, dtype=np.float32)

    # Per controller: each LED's place along the wire, a pen start delay that grows along the venue,
    # how flat the wire runs there (ground lines and tent edges), and how far it hangs below its strand's top.
    wire01 = np.zeros(n, dtype=np.float32)
    wire_delay = np.zeros(n, dtype=np.float32)
    flat = np.zeros(n, dtype=np.float32)
    below_top = np.ones(n, dtype=np.float32)
    for c in np.unique(cnum):
        idx = np.flatnonzero(cnum == c)
        idx = idx[np.argsort(wire[idx], kind="stable")]
        w_lo, w_hi = float(wire[idx[0]]), float(wire[idx[-1]])
        wire01[idx] = (wire[idx] - w_lo) / max(1.0, w_hi - w_lo)
        wire_delay[idx] = 5.0 * np.clip((float(np.median(s[idx])) - s_lo) / max(1e-3, s_hi - s_lo), 0.0, 1.0)
        if len(idx) >= 48:
            # Verticality over a 41-LED window, so the U-turn at the foot of a hanging strand is not "flat".
            step = pts[idx[6:]] - pts[idx[:-6]]
            vert = np.abs(step[:, 1]) / np.maximum(np.linalg.norm(step, axis=1), 1e-6)
            vert = np.convolve(np.pad(vert, (23, 23), mode="edge"), np.ones(41) / 41.0, mode="valid")
            flat[idx] = 1.0 - _ss(0.30, 0.55, vert)
            # Height of the nearest strand top along the wire (a hanging leg is under 28 LEDs long).
            y = pts[idx, 1]
            y_top = np.lib.stride_tricks.sliding_window_view(np.pad(y, (28, 28), mode="edge"), 57).max(axis=1)
            below_top[idx] = (y_top - y) / scale + flat[idx]

    rng = np.random.default_rng(20261210)
    jw_idx = np.flatnonzero(rng.random(n) < 0.25)

    density_gain = np.ones(n, dtype=np.float32)
    if n > 8:
        sq = np.sum(pts * pts, axis=1)
        counts = np.ones(n, dtype=np.float32)
        rad2 = np.float32((0.10 * scale) ** 2)
        for s0 in range(0, n, 512):
            blk = sq[s0 : s0 + 512, None] + sq[None, :] - 2.0 * (pts[s0 : s0 + 512] @ pts.T)
            counts[s0 : s0 + 512] = np.maximum(1.0, np.sum(blk < rad2, axis=1))
        excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
        density_gain = np.clip(1.0 / np.sqrt(excess), 0.36, 1.0).astype(np.float32)

    return {
        "key": key,
        "cids": cids,
        "cid_ref": None,
        "h": h,
        "s": s,
        "r": r,
        # Static part of each fold and ray phase, as flat arrays (a per-frame matmul costs five times more).
        "fold_p": [np.ascontiguousarray(c) for c in (np.stack([s, r], axis=1) @ _K_FOLD.T).T],
        "ray_p": [np.ascontiguousarray(c) for c in (np.stack([s, r], axis=1) @ _K_RAY.T).T],
        "s_lo": s_lo,
        "s_span": max(1e-3, s_hi - s_lo),
        "crown": crown,
        "wire01": wire01,
        "wire_delay": wire_delay,
        # Near its own strand's top the curtain is half as bright, so it never scatters into hot tips.
        "top_gain": (0.5 + 0.5 * _ss(0.04, 0.20, below_top)).astype(np.float32),
        "wire_id": cnum.astype(np.int64),
        "flat_idx": np.flatnonzero(flat > 0.01),
        "flat_w": flat[flat > 0.01],
        "jw_idx": jw_idx,
        "jw_rate": 1.0 / rng.uniform(1.0, 2.0, size=len(jw_idx)),
        "jw_phase": rng.uniform(0.0, 1.0, size=len(jw_idx)),
        "jw_seed": rng.integers(0, 2**31, size=len(jw_idx), dtype=np.int64),
        "gain255": (density_gain * np.float32(255.0))[:, None],
    }


def _breakup(k: int, drama: float) -> tuple[float, float]:
    """Start time and strength (0 when skipped) of the breakup in slot k."""
    on = drama > 0.01 and _h01("break-on", k) < 0.35 + 0.65 * drama
    return (k + 0.20 + 0.45 * _h01("break", k)) * _BREAK_S, min(1.0, 0.35 + 0.9 * drama) if on else 0.0


def _ramp(x: np.ndarray, stops: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Colour ramp for x in [0, 1] through a 2048-step table (three times faster than np.interp per LED)."""
    lut = np.stack([np.interp(_LUT_X, stops, colors[:, c]) for c in range(3)], axis=1).astype(np.float32)
    return lut[(x * np.float32(2047.0)).astype(np.intp)]


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Aurora Veil onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    drama = float(np.clip(params.get("drama", DEFAULTS["drama"]), 0.0, 1.5))
    jewels = float(np.clip(params.get("jewels", DEFAULTS["jewels"]), 0.0, 1.5))
    palette = float(np.clip(params.get("palette", DEFAULTS["palette"]), 0.0, 1.0))
    pin_hue = 360.0 * palette if palette > 0.015 else None

    state = getattr(ctx, "state", None) if ctx is not None else None
    t_local = float(t) * max(0.0, float(params.get("speed", 1.0)))
    tt = t_local + (_clock_start(state, t_local) if state is not None else 0.0)
    if state is None:
        state = {}

    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    cid_list = getattr(ctx, "controller_ids", None)
    lidx = getattr(ctx, "led_indices", None)
    wired = cid_list is not None and lidx is not None and len(cid_list) == n and len(lidx) == n
    key = hashlib.blake2b(pts.tobytes(), digest_size=8).digest()
    topo = state.get(_STATE_KEY)
    # The engine reuses one controller list, so an identity check skips comparing 4,000 strings a frame.
    if topo is not None and topo["key"] == key and wired and topo["cid_ref"] is not cid_list:
        topo = topo if topo["cids"] == tuple(cid_list) else None
    if topo is None or topo["key"] != key or (not wired and topo["cids"]):
        topo = _build_topology(pts, tuple(cid_list) if wired else None, lidx if wired else None, key)
        state[_STATE_KEY] = topo
    if wired:
        topo["cid_ref"] = cid_list
    h, s = topo["h"], topo["s"]

    # ── Scalars for this frame: slow drifts, the breakup and the tracing passage ────────────────
    kb = math.floor(tt / _BREAK_S)
    t_break, brk = _breakup(kb, drama)
    tau_b = tt - t_break
    brk_near = brk > 0.0 and -14.0 < tau_b < 36.0
    kt = math.floor(tt / _TRACE_S)
    tau_t = tt - (kt + 0.15 + 0.60 * _h01("trace", kt)) * _TRACE_S
    trace_on = 0.0 < tau_t < 32.0
    if trace_on:
        # A tracing passage that would touch a breakup is skipped whole, decided from its start time
        # so it can never switch off half way.
        t0 = tt - tau_t
        k0 = math.floor(t0 / _BREAK_S)
        trace_on = not any(b > 0.0 and t0 - 36.0 < e < t0 + 46.0 for e, b in (_breakup(k, drama) for k in (k0 - 1, k0, k0 + 1)))

    amp = 0.775 + 0.225 * _wob(tt, 1289.0)
    arc = 1.12 * (1.0 + 0.08 * _wob(tt, 1861.0, 0.3))
    tilt = 0.22 + 0.06 * _wob(tt, 977.0, 0.6)
    theta = _TWO_PI * math.fmod(tt / (431.0 * math.sqrt(2.0)), 1.0)

    # Breakup timing per LED: `local` is seconds since the front reached its strand, `front` the height
    # the climbing light has reached there, `hush` the quiet that holds until the light has covered it.
    local = front = hush = None
    if brk_near:
        origin = int(_h01("break-from", kb) * 3.0)
        if origin == 2:
            dist = np.hypot(s - topo["crown"][0], topo["r"] - topo["crown"][1])
        else:
            dist = (s - np.float32(topo["s_lo"])) if origin == 0 else (np.float32(topo["s_lo"] + topo["s_span"]) - s)
        local = np.float32(tau_b) - np.clip(dist * np.float32(6.0 / topo["s_span"]), 0.0, 8.0)  # 6 s to cross
        quiet = float(_ss(-12.0, -5.0, tau_b))
        front = np.float32(-0.35) + np.float32(1.65 / 7.5) * np.clip(local, 0.0, 13.3)  # ground to crown in about 5 s
        hush = np.float32(quiet) * (1.0 - _ss(0.45, 1.0, front - h))

    # ── 1. The hem field and the position of each LED inside its arc ────────────────────────────
    beat, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, _, afterglow = params.get("_music_tail", (0.0, 0.0, 0.0))
    phase = np.mod(tt * _W_FOLD + _O_FOLD, _TWO_PI).astype(np.float32)
    phase[0] += np.float32(0.5 * swell)
    f0, f1 = topo["fold_p"]
    hem = np.sin(f0 + phase[0]) * np.float32(_A_FOLD[0] * amp) + np.sin(f1 + phase[1]) * np.float32(_A_FOLD[1] * amp)
    hem += np.float32(tilt * math.cos(theta)) * s + np.float32(tilt * math.sin(theta)) * topo["r"]
    hem += np.float32(0.04 * beat + 0.02 * echo)
    # Let the lift travel from one end of the curtain to the other.
    if echo != beat:
        across = np.clip((s - np.float32(topo["s_lo"])) / np.float32(topo["s_span"]), 0.0, 1.0)
        hem += np.float32(0.035 * (echo - beat)) * across
    x = (h - hem) * np.float32(1.0 / arc) - np.float32(math.fmod(tt / _RISE_S, 1.0))
    arc_i = np.floor(x)
    x -= arc_i
    ray_phase = np.mod(tt * _W_RAY, _TWO_PI).astype(np.float32)
    ray_phase[0] += np.float32(0.65 * treble)
    ray_phase[1] -= np.float32(0.44 * afterglow)
    r0, r1 = topo["ray_p"]
    rays = np.sin(r0 - ray_phase[0]) + np.sin(r1 - ray_phase[1])
    reach = np.float32(0.84) + np.float32(0.10) * rays
    if hush is not None:
        # The hush collapses each curtain down onto its hem.
        reach = reach * (1.0 - np.float32(0.95) * hush)
    x = np.minimum(x / reach, 1.0)
    bass, mid, _ = params.get("_audio", (0.0, 0.0, 0.0))
    if bass:
        x -= np.maximum(x - 0.22, 0.0) * (1.0 - x) * np.float32(0.23 * bass)

    # ── 2. Light and colour. Each arc breathes on its own phase and the rays make strands flare and
    # dim. Both only scale the light above the night level, so they never shift a hue. Both stay
    # shallow, because a warm core that fades far turns brown.
    # The colour table moves slowly, so it is built 13 times a second and blended in between.
    slot = math.floor(tt * 13.0)
    cached = state.get(_PAL_KEY)
    if cached is None or cached[0] != (slot, pin_hue):
        nxt = _palette((slot + 1) / 13.0, pin_hue)
        was = cached[2] if cached is not None and cached[0] == (slot - 1, pin_hue) else _palette(slot / 13.0, pin_hue)
        cached = ((slot, pin_hue), was, nxt)
        state[_PAL_KEY] = cached
    mix = np.float32(tt * 13.0 - slot)
    pal = {name: cached[1][name] * (1.0 - mix) + cached[2][name] * mix for name in cached[1]}
    night = pal["night"]
    ix = (x * np.float32(2047.0)).astype(np.intp)
    breath = math.fmod(_TWO_PI * tt / 43.0 + 2.4 * math.floor(tt / _RISE_S), _TWO_PI)
    gain = (np.float32(0.78) + np.float32(0.22) * np.sin(np.float32(breath) - np.float32(2.4) * arc_i)) * topo["top_gain"]
    level = np.float32(_NIGHT) + _LVL[ix] * gain * (np.float32(0.85) + np.float32(0.075) * rays)
    rgb = pal["col"][ix] * level[:, None]
    if hush is not None:
        gone = np.reshape(hush * hush * hush, (-1, 1))  # the last sliver of curtain fades once it is under one LED
        rgb = rgb * (1.0 - gone) + night[None, :] * gone
    # Flat runs (ground lines, tent edges) never drop under 50% drive, so the base of the shape reads.
    fi = topo["flat_idx"]
    if len(fi) > 0:
        base = rgb[fi]
        peak = np.maximum(np.maximum(base[:, 0], base[:, 1]), np.maximum(base[:, 2], np.float32(1e-3)))
        rgb[fi] = base * (1.0 + topo["flat_w"] * (np.maximum(1.0, 0.5 / peak) - 1.0))[:, None]

    # ── 3. Shooting stars: a comet runs a controller's wire end to end over the living sky. Most
    # passages pick one or two wires. One in four is a shower on every wire.
    calm = 1.0
    if trace_on:
        shower = _h01("shower", kt) < 0.25
        picked = _vhash01(topo["wire_id"] * 7919 + kt % 1_000_003) < (1.0 if shower else 0.25)
        ahead = topo["wire01"] - ((np.float32(tau_t) - topo["wire_delay"]) * np.float32(1.0 / 14.0) - np.float32(0.12))
        env = picked * np.float32(1.0 - _ss(28.0, 31.5, tau_t))
        tail = np.exp(np.minimum(ahead, 0.0) * np.float32(1.0 / (0.07 + 0.01 * mid))) * _ss(0.08, 0.0, ahead) * (np.float32(0.85) * env)
        # The tail lifts each LED toward full drive in its own hue, so it never mixes two colours.
        peak = np.maximum(rgb.max(axis=1), np.float32(1e-3))
        rgb *= (1.0 + tail * (1.0 / peak - 1.0))[:, None]
        rgb = np.maximum(rgb, (np.exp(-np.square(ahead * np.float32(1.0 / 0.035))) * env)[:, None])
        if shower:
            calm = 1.0 - float(_ss(0.0, 3.0, tau_t)) * (1.0 - float(_ss(27.0, 31.0, tau_t)))

    # ── 4. Breakup: a hush, then light climbs every strand behind a front that crosses the venue ─
    if brk_near:
        # Behind the climbing front each strand is one tall ray in the three hues of the scheme: the
        # border hue at the foot, the core hue brightening upward, the tail hue at the crown, a pale
        # rim on both boundaries. The boundaries keep rolling sideways.
        rim, glow, crest = pal["core"], pal["core"], pal["pale"]
        full = np.stack([pal["fringe"], pal["fringe"], crest, 0.45 * glow, glow, crest, pal["tail"], pal["tail"]])
        roll = np.float32(0.06) * np.sin(r0 - np.float32(math.fmod(0.8 * tau_b, _TWO_PI)))
        roll += np.float32(0.05) * np.sin(r1 + np.float32(math.fmod(0.5 * tau_b, _TWO_PI)))
        ray = _ramp(np.clip(h + roll, 0.0, 1.0), _RAY_STOPS, full)
        # The rays leave as a curtain that falls from the crown, with a dim seam so no mix reads grey.
        fall = _ss(0.0, 0.3, np.float32(0.13) * (local - 14.0) - (1.0 - np.clip(h, 0.0, 1.0)))
        surge = (np.float32(brk) * _ss(0.0, 0.40, front - h) * (1.0 - fall))[:, None]
        rgb = (rgb * (1.0 - surge) + ray * surge) * (1.0 - np.float32(2.4 * brk) * fall * (1.0 - fall))[:, None]
        # The leading edge: a skirt in the band colour with a pale core, so its fringe is never grey.
        edge = np.exp(-np.square((h - front) * np.float32(1.0 / 0.14))) * _ss(0.0, 1.2, local) * (1.0 - _ss(6.7, 8.1, local))
        edge = (np.float32(brk) * edge)[:, None]
        rgb = np.maximum(rgb * (1.0 - edge), rim[None, :] * edge + (crest - rim)[None, :] * (edge * edge))
        calm *= 1.0 - quiet * (1.0 - float(_ss(22.0, 34.0, tau_b)))

    # ── 5. Glitter: single LEDs inside the bright band flare toward white ───────────────────────
    jw: np.ndarray = topo["jw_idx"]
    glitter = min(1.0, jewels * calm * (0.75 + 0.25 * _wob(tt, 743.0, 0.1)))
    if glitter > 0.01 and len(jw) > 0:
        u64 = tt * topo["jw_rate"] + topo["jw_phase"]
        k64 = np.floor(u64)
        on = _vhash01(k64.astype(np.int64) * 7919 + topo["jw_seed"]) < 0.45
        xj = x[jw]
        in_band = _ss(0.06, 0.11, xj) * (1.0 - _ss(0.24, 0.31, xj))
        twinkle = np.power(np.sin(np.pi * (u64 - k64)), 3.0).astype(np.float32) * on * in_band * np.float32(glitter)
        rgb[jw] = np.maximum(rgb[jw], (0.4 * pal["pale"] + 0.6)[None, :] * (twinkle * gain[jw])[:, None])

    # ── 6. Dense-cluster damping and a clean dark floor ─────────────────────────────────────────
    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
