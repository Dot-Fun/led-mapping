"""Aurora Veil: the venue under one aurora curtain that never repeats.

One scalar field drives the whole picture: the height of the curtain's lower hem, a nearly flat
surface that tilts, folds and drifts upward. Colour is a function of height above the hem only: a
white-hot crest on a full-drive band with a sharp lower edge, a glow above it in the body hue, then a
deep body that darkens until the next hem. Every LED stays lit, so the strands never break.

Over that field:
  * Folds and rays: the hem rolls from strand to strand, and the reach of the band above it varies
    across the curtain as travelling waves.
  * Glitter: single LEDs inside the bright band flare toward white.
  * Tracing: one comet for each controller runs its wire end to end, a white head with a long bright tail.
  * Breakup: a hush, then light climbs every strand behind a front that crosses the venue. It holds
    as three zones with white rims that keep rolling: band colour at the foot and the crown, body between.
  * A new sky enters from the ground with the next hem and climbs, so two skies never cross-fade.

Nothing cycles. Folds use irrational frequency ratios, events and skies come from a hash of an
unbounded slot counter, and the clock starts from wall time so a restart does not replay the opening.
Palette values are linear light (the controllers run with gamma correction off).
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
    "One aurora curtain over the whole venue: a bright band with a sharp hem climbs through every strand "
    "over a deep glowing body, comets of light run the wires, and now and then the sky breaks open and "
    "light races to the crown. Six skies, hashed events and irrational rhythms, so no evening ever repeats."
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
_T0_ENV = "AURORA_VEIL_T0"  # pins the clock start so previews and tests are repeatable

# Slot lengths in seconds. Their ratios are irrational, so the three schedules never line up twice.
_SKY_S = 173.0
_BREAK_S = 257.0
_TRACE_S = 257.0 * _PHI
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

# Position inside one arc, 0 at the hem: trough, white-hot crest, band, band, glow, body, trough.
# The band is the only thing at full drive in its own colour. Above it the body glows at full drive
# in the body hue and fades, so the tail never mixes two hues into grey. Every LED stays lit.
_STOPS = np.array([0.0, 0.05, 0.12, 0.30, 0.37, 0.68, 0.90, 1.0], dtype=np.float64)
_LUT_X = np.linspace(0.0, 1.0, 2048)
_ROW_LO, _ROW_CREST, _ROW_RIM, _ROW_GLOW = 0, 1, 2, 4
_X_GLOW = 0.37
# Breakup rays over full scene height: a short foot in the band colour, a long body that brightens
# upward, the band colour again at the crown, with a white rim on each of the two boundaries.
_RAY_STOPS = np.array([0.0, 0.12, 0.16, 0.20, 0.66, 0.70, 0.74, 1.0], dtype=np.float64)


def _sky(rim, body_hi, body_lo) -> np.ndarray:
    crest = tuple(0.45 * c + 0.55 for c in rim)
    glow = tuple(c / max(body_hi) for c in body_hi)
    return np.array([body_lo, crest, rim, rim, glow, body_hi, body_lo, body_lo], dtype=np.float32)


# Each sky is one bright band colour over a body in one deep hue family. The six bodies are six
# different families and the six bands six different colours. Sky slots alternate between the even
# and the odd rows, so the same sky never comes twice in a row.
_SKIES = np.stack(
    [
        _sky((0.10, 1.00, 0.45), (0.00, 0.30, 0.38), (0.00, 0.16, 0.24)),  # Emerald: spring green on deep teal
        _sky((1.00, 0.28, 0.42), (0.45, 0.00, 0.06), (0.26, 0.00, 0.07)),  # Rose: pink on wine red
        _sky((0.35, 0.90, 1.00), (0.00, 0.08, 0.60), (0.00, 0.05, 0.36)),  # Sapphire: ice on deep blue
        _sky((1.00, 0.50, 0.02), (0.22, 0.00, 0.53), (0.12, 0.00, 0.32)),  # Imperial: gold on violet
        _sky((0.45, 0.50, 1.00), (0.48, 0.00, 0.42), (0.26, 0.00, 0.28)),  # Orchid: periwinkle on magenta
        _sky((0.70, 1.00, 0.05), (0.00, 0.34, 0.08), (0.00, 0.20, 0.06)),  # Verdant: chartreuse on forest green
    ]
)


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
        # Near its own strand's top the band turns into body glow, so it leaves each strand as one soft
        # edge and never scatters into bright tips on the ragged tops.
        "top_x": (np.float32(_X_GLOW) * (1.0 - _ss(0.04, 0.20, below_top))).astype(np.float32),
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


def _sky_ramp(k: int, pin: int) -> np.ndarray:
    """Colours of sky slot k: a hashed pick from the even rows for even slots and the odd rows for odd ones."""
    if pin >= 0:
        return _SKIES[pin]
    return _SKIES[2 * int(_h01("sky", k) * (len(_SKIES) // 2)) + k % 2]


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
    pin = min(len(_SKIES) - 1, int((palette - 0.015) / 0.985 * len(_SKIES))) if palette > 0.015 else -1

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
    phase = np.mod(tt * _W_FOLD + _O_FOLD, _TWO_PI).astype(np.float32)
    f0, f1 = topo["fold_p"]
    hem = np.sin(f0 + phase[0]) * np.float32(_A_FOLD[0] * amp) + np.sin(f1 + phase[1]) * np.float32(_A_FOLD[1] * amp)
    hem += np.float32(tilt * math.cos(theta)) * s + np.float32(tilt * math.sin(theta)) * topo["r"]
    x = (h - hem) * np.float32(1.0 / arc) - np.float32(math.fmod(tt / _RISE_S, 1.0))
    arc_i = np.floor(x)
    x -= arc_i
    ray_phase = np.mod(tt * _W_RAY, _TWO_PI).astype(np.float32)
    r0, r1 = topo["ray_p"]
    reach = np.float32(0.84) + np.float32(0.10) * (np.sin(r0 - ray_phase[0]) + np.sin(r1 - ray_phase[1]))
    if hush is not None:
        # The hush collapses the band down onto its hem, so band and body never cross-fade to grey.
        reach = reach * (1.0 - np.float32(0.95) * hush)
    x = np.minimum(x / reach, 1.0)
    x = np.maximum(x, topo["top_x"])

    # ── 2. Colour from the sky. A new sky enters from the ground with the next hem and climbs: each
    # arc keeps the sky it was born under, so two skies meet only at the sharp hem and never cross-fade.
    ks = math.floor(tt / _SKY_S)
    sky = _sky_ramp(ks, pin)
    rgb = _ramp(x, _STOPS, sky)
    # Arcs born less than two rises into this slot still wear the last sky.
    old = arc_i > (math.floor(tt / _RISE_S) - math.ceil(ks * _SKY_S / _RISE_S) - 2)
    sky_old = _sky_ramp(ks - 1, pin) if pin < 0 and old.any() else None
    if sky_old is not None:
        rgb[old] = _ramp(x[old], _STOPS, sky_old)
    if hush is not None:
        gone = np.reshape(hush * hush * hush, (-1, 1))  # the last sliver of band fades once it is under one LED
        rgb = rgb * (1.0 - gone) + sky[_ROW_LO][None, :] * gone
    # Flat runs (ground lines, tent edges) never drop under 50% drive, so the base of the shape reads.
    fi = topo["flat_idx"]
    if len(fi) > 0:
        base = rgb[fi]
        peak = np.maximum(np.maximum(base[:, 0], base[:, 1]), np.maximum(base[:, 2], np.float32(1e-3)))
        rgb[fi] = base * (1.0 + topo["flat_w"] * (np.maximum(1.0, 0.5 / peak) - 1.0))[:, None]

    # ── 3. Tracing: one comet for each controller runs its wire end to end over the living sky ───
    calm = 1.0
    if trace_on:
        ahead = topo["wire01"] - ((np.float32(tau_t) - topo["wire_delay"]) * np.float32(1.0 / 14.0) - np.float32(0.12))
        env = np.float32(1.0 - _ss(28.0, 31.5, tau_t))
        tail = np.exp(np.minimum(ahead, 0.0) * np.float32(1.0 / 0.07)) * _ss(0.08, 0.0, ahead) * (np.float32(0.85) * env)
        # The tail lifts each LED toward full drive in its own hue, so it never mixes two colours.
        peak = np.maximum(rgb.max(axis=1), np.float32(1e-3))
        rgb *= (1.0 + tail * (1.0 / peak - 1.0))[:, None]
        rgb = np.maximum(rgb, (np.exp(-np.square(ahead * np.float32(1.0 / 0.035))) * env)[:, None])
        calm = 1.0 - float(_ss(0.0, 3.0, tau_t)) * (1.0 - float(_ss(27.0, 31.0, tau_t)))

    # ── 4. Breakup: a hush, then light climbs every strand behind a front that crosses the venue ─
    if brk_near:
        # Behind the climbing front each strand is one tall ray in the sky the breakup began under: band
        # colour at the foot and the crown, a body that brightens upward between them, a white rim on
        # both boundaries. The boundaries keep rolling sideways.
        sky_b = _sky_ramp(math.floor(t_break / _SKY_S), pin)
        rim, glow, crest = sky_b[_ROW_RIM], sky_b[_ROW_GLOW], sky_b[_ROW_CREST]
        full = np.stack([rim, rim, crest, 0.45 * glow, glow, crest, rim, rim])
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
        in_band = _ss(0.03, 0.07, xj) * (1.0 - _ss(0.24, 0.31, xj))
        twinkle = np.power(np.sin(np.pi * (u64 - k64)), 3.0).astype(np.float32) * on * in_band * np.float32(glitter)
        tint = 0.3 * sky[_ROW_RIM] + 0.7
        if sky_old is not None:
            tint = np.where(old[jw, None], 0.3 * sky_old[_ROW_RIM] + 0.7, tint)
        rgb[jw] = np.maximum(rgb[jw], tint * twinkle[:, None])

    # ── 6. Dense-cluster damping and a clean dark floor ─────────────────────────────────────────
    out = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, np.float32(0.0), np.maximum(out, np.float32(6.0)))
    if as_f32:
        return out.astype(np.float32, copy=False)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)
