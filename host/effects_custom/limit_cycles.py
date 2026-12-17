"""Two Rhythms: every wire keeps a beat, and a polynomial law leaves room for exactly two.

Source: github.com/openai/math, family 143 (preprints of 2026-09-24, read as raw research data, not yet
checked outside OpenAI). "Uniform bounds for planar polynomial limit cycles" claims that a planar polynomial
vector field of degree d has at most B(d) limit cycles, for a finite B(d) that depends on d alone (existence
only, no formula). "Two limit cycles for quintic Lienard systems" claims the exact value two for the classical
oscillator x'' + f(x) x' + x = 0 with quartic damping f.

What that unlocks. A limit cycle is a rhythm that a system falls into and keeps: a heartbeat, a valve
oscillator, a predator and prey cycle. Before, nobody could rule out that polynomial laws of one fixed degree
hide more and more rhythms as their coefficients change. If the papers hold, the list of rhythms of such a
model is closed in advance: for the quintic oscillator, when you have found two there is no hidden third. Laws
that are not polynomial have no such ceiling: sine damping gives infinitely many cycles (D'Heedene 1969). The
unlock stays inside mathematics and modelling. This mode claims no device that it builds.

The mode has no drawn shape. Its form is who keeps time with whom.

  * Every stretch of wire between two hairpin turns is one oscillator: a strand of the forest, a piece of the
    stairs. Its state is an amplitude. The cycle it is on sets its tempo and its hue, and it shows them as one
    light that runs up the wire and back once per beat, with a tail as long as the wire, so the strand wears
    its rhythm's colour. A wire between two cycles shows both beats, each fainter, while its hue turns.
  * The cycles are the zeros of the paper's own quantity, the averaged displacement of the sharpness section,
    -k s (s^2 - 1)(s^2 - 4), plus a share of sine damping, -a sqrt(s) sin(pi s). The quintic part has its
    cycles at amplitudes 1 and 2 (the paper's example). The sine part shares those two and adds a cycle near
    every further whole number. Cycles near even amplitudes attract and cycles near odd amplitudes repel.
    The mode solves for the cycles and sends each wire to the attracting cycle of its basin. It does not
    integrate the law, and it takes the odd whole numbers as the edges of the basins.
  * The two cycles that every law here keeps live on the venue's two longest circuits of wire. The attracting
    cycle (amplitude 2, rose, one beat in 8 s) is a train of pulses on the longest one. The repelling cycle
    (amplitude 1, cyan, one beat in 8/phi s) is a train on the second.
  * While the sine share is high the wires fall into camps: one camp per attracting cycle (amplitudes 2, 4, 6,
    8), each with its own tempo and colour. As the law turns polynomial the outer cycles cancel in pairs, an
    attracting one with the repelling one below it. The turn crosses the venue in 12 s, and wire by wire the
    camp's hue turns and its lights fall into step with the next camp. At the end every wire keeps the rose
    beat, and the cyan beat is kept by its circuit alone.
  * Gusts keep kicking wires to new amplitudes, hardest in the middle of the gust, and hold them there for
    5 s. Some gusts cover one whole fixture, picked fixture by fixture and not wire by wire, so the outlying
    fixtures (the tree, the stairs, the art space) join the camps as often as the forest does. Under the polynomial law a kicked patch shows rings of many hues, and all of it comes back to the
    one beat. Now and then one wire is
    kicked below amplitude 1. It keeps the cyan tempo for a few seconds, cannot hold it, and dies back to a
    sea-green rest until its next kick: the repelling cycle is the threshold. A third beat never forms.

A wire in step with the rose beat is timed by its place: three spiral arms of phase turn round the middle of
the crowd, and the pulses on the rose circuit are the same arms where they cross that wire. So neighbours are
always out of step and nothing rises or falls as a level front.

Colour (OKLab hue, linear light). The attracting cycle is hot magenta-rose (hue 356) and the repelling cycle
is electric cyan (hue 195), nearly opposite on the wheel, because the two kinds of cycle are the two signs of
one quantity, the slope of the return map minus 1. Rose is the field: it is the one beat every law keeps, so
it is what most wires show most of the time. The further cycles of the sine law step on round the wheel from
rose by the golden angle of 137.5 degrees: lime, blue-violet, coral. So a guest counts rhythms by counting
colours, the wild law spreads over the whole wheel, and cyan belongs to one circuit alone. A hue only ever
turns, because it is a function of amplitude, and across a camp's whole basin it is that camp's own. Dim lime
reads olive and dim coral brown on these LEDs, so a tail turns its hue a little as it dims: lime toward green,
coral toward red. Each camp colour is scaled to give about the same light. A wire at rest is sea green. There
is no gold in this mode.

Golden ratio: the hue steps, the scatter of the wires where two camps meet, the tempos of the cycles (8 s times powers of phi and of its square root, so no
two beats line up twice), and the slot lengths of the gusts (21 s times 1/phi, 1, phi, phi^2).

Nothing loops. The law and the gusts come from hashes of unbounded slot counters on the wall clock, and every
phase is reduced in float64. LEDMAP_T0 pins the clock for previews and tests. The mode reads no viewpoint and
no scan data: it needs only the LED positions and their order on each controller's wire.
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

NAME = "Two Rhythms"
DESCRIPTION = (
    "Every strand keeps its own beat in its own colour: a light that runs up the wire and back. At times the "
    "forest splits into camps with many beats. Then camp by camp the beats give way, until every strand keeps "
    "time with the rose pulses on the longest circuit of wire, and the cyan pulses on the second circuit keep "
    "the only other beat, alone. Hilbert's sixteenth problem: a polynomial law has room for two."
)
DEFAULTS = {
    "speed": 1.0,
    "wild": 1.0,
    "gusts": 0.6,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_GOLDEN_DEG = 360.0 / (_PHI * _PHI)
# The venue's wires live here, not in ctx.state: Studio clears ctx.state each time a controller drops or returns.
_LIVE: dict[str, Any] = {}


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ── The law ──────────────────────────────────────────────────────────────────────────────────────────────
_S = np.linspace(0.0, 9.2, 369)  # amplitude grid
_DS = float(_S[1] - _S[0])
_Q5 = -0.033 * _S * (_S**2 - 1.0) * (_S**2 - 4.0)  # the quintic law: cycles at amplitudes 1 and 2
_QW = -0.12 * np.sqrt(_S) * np.sin(np.pi * _S)  # sine damping: a cycle at every whole number
_CAMPS = 3  # cycles of the sine law beyond the shared two: attracting at 4, 6, 8
_DIAL_AT = (0.30, 0.62, 0.88)  # dial values at which the pairs (3, 4), (5, 6), (7, 8) are born
_BAND = 0.13  # a camp slides to the next one while the dial falls through this much below its birth value
_PLATEAUS = (0.0, 0.40, 0.69, 1.0)  # dial values the law rests at: two cycles, then one more pair each
_PLATEAU_P = (0.44, 0.60, 0.80)  # cumulative chance of the first three
_EPOCH_S = 29.0 * _PHI  # the law heads for a new hashed plateau every epoch
_SWEEP_S = 12.0  # a turn of the law takes this long to cross the venue


def _pair_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sine share at which each outer pair is born, the amplitude where it is born, and the attractors by dial."""
    share, merge = [], []
    for j in range(1, _CAMPS + 1):
        lobe = (_S > 2 * j + 1.02) & (_S < 2 * j + 1.98)
        ratio = -_Q5[lobe] / _QW[lobe]  # the pair exists while the share is above the least of this
        share.append(float(ratio.min()))
        merge.append(float(_S[lobe][int(np.argmin(ratio))]))
    dial = np.linspace(0.0, 1.0, 257)
    att = np.empty((len(dial), _CAMPS))
    for i, d in enumerate(dial):
        q = _Q5 + _share(float(d), np.array(share)) * _QW
        for j in range(1, _CAMPS + 1):
            k = np.flatnonzero((q[:-1] > 0.0) & (q[1:] <= 0.0) & (_S[:-1] > 2 * j + 1) & (_S[:-1] < 2 * j + 2.5))
            att[i, j - 1] = _S[k[-1]] + _DS * q[k[-1]] / (q[k[-1]] - q[k[-1] + 1]) if len(k) else merge[j - 1]
    return np.array(share), np.array(merge), att


def _share(dial: float, born: np.ndarray) -> float:
    """Sine share of the law at a dial value. It is 0 at dial 0, and each pair is born at its dial value."""
    if dial <= _DIAL_AT[0]:
        return float(born[0]) * (dial / _DIAL_AT[0]) ** 3
    return float(np.exp(np.interp(dial, _DIAL_AT, np.log(born)) + max(0.0, dial - _DIAL_AT[-1]) * 6.0))


_BORN, _, _ATTRACT = _pair_tables()

# ── Beats and colours of the cycles ──────────────────────────────────────────────────────────────────────
_TEETH = np.array([1.0, 2.0, 4.0, 6.0, 8.0])  # amplitudes of the cycles that carry a beat
_BEAT_S = 8.0 * np.array([1.0 / _PHI, 1.0, _PHI**0.5, _PHI, _PHI**1.5])  # seconds per beat of each
_HUE_AT = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 8.0])
_ROSE_HUE = 356.0  # OKLab hue of the attracting cycle: hot magenta-rose
# Hue of each of those amplitudes, in degrees from rose: rest (sea green), cyan, rose, lime, blue-violet, coral.
# Cyan sits nearly opposite rose. The camps of the sine law step on round the wheel by the golden angle.
_HUE_REL = np.array([-181.0, -161.0, 0.0, _GOLDEN_DEG, 2.0 * _GOLDEN_DEG, 3.0 * _GOLDEN_DEG])
_HUE_ROWS, _LEVELS = 512, 128
_HUE_LO, _HUE_HI = float(_HUE_REL.min()) - 5.0, float(_HUE_REL.max()) + 5.0


def _hue_by_amplitude() -> np.ndarray:
    """Hue of every amplitude on the grid. Across a camp's basin the hue is that camp's own, so a camp is one colour.

    A newborn camp's cycle sits near amplitude 3.3, not at its whole number, so the hue turns near the odd
    amplitude that bounds the basin.
    """
    k = np.clip(np.searchsorted(_HUE_AT, _S, side="right"), 1, len(_HUE_AT) - 1)
    f = np.clip((_S - _HUE_AT[k - 1]) / (_HUE_AT[k] - _HUE_AT[k - 1]), 0.0, 1.0)
    return _HUE_REL[k - 1] + (_HUE_REL[k] - _HUE_REL[k - 1]) * np.where(k >= 3, _ss(0.25, 0.6, f), f)


_HUE_OF = _hue_by_amplitude()

# Light along a wire, by distance behind the runner in beats: head, a tail one wire long, then the soft front of
# the next pass. The front takes a seventh of a beat, so no LED steps far in one frame.
_PROFILE = np.interp(np.linspace(0.0, 1.0, 1024), [0.0, 0.06, 0.16, 0.35, 0.55, 0.80, 1.0], [1.0, 0.96, 0.58, 0.40, 0.28, 0.20, 0.20])
_PROFILE[-144:] = 0.20 + 0.80 * (0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, 144)))
_PROFILE = _PROFILE.astype(np.float32)
_BODY = 0.74  # level of a wire without a beat. It gives the light that a wire with a beat gives on average

_ARMS = 3  # spiral arms of phase round the middle of the crowd
_TWIST = 0.6  # beats of phase per crowd radius, outward
# Slot lengths: small gusts, larger gusts, a gust over the whole venue, and a gust over one whole fixture
_GUST_S = 21.0 * np.array([1.0, _PHI, _PHI * _PHI, 1.0 / _PHI])
_GUST_BACK = (6, 4, 3, 9)  # slots of each kind that reach back past the last gust over the whole venue (up to 94 s)
_PUSH_S = 8.0  # a gust pushes a wire to its new amplitude over this long. At most four kicks reach a wire inside it
_SOFT_AFTER_S = 18.0  # a wire kicked below the threshold is kicked again after this long
_SEED_LO, _SEED_SPAN = 2.0, 6.4  # kicks land between amplitude 2 and 8.4
_LIFT = 0.22  # the dimmest level on a circuit: its pulses run over a lit wire

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float) -> np.ndarray:
    """720 colours at even steps of OKLab hue, as linear RGB: the most saturated light the LEDs make at each hue.

    Hues lighter than `lightness` are driven lower, so yellow and cyan do not outshine blue and violet.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    return np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)


_VIVID = _wheel(0.84)


def _palette() -> np.ndarray:
    """Colour of (hue of an amplitude, level of light), flattened to one table of linear RGB."""
    rel = np.linspace(_HUE_LO, _HUE_HI, _HUE_ROWS)[:, None]
    level = np.linspace(0.0, 1.0, _LEVELS)[None, :]
    # Dim lime reads olive and dim coral brown on these LEDs. So light turns its hue a little as it dims: lime
    # toward green, coral toward red, cyan toward azure.
    home = np.interp(rel, _HUE_REL, [0.0, 10.0, -6.0, 12.0, 0.0, -18.0])
    hue = (_ROSE_HUE + rel + home * 0.7 * (1.0 - level) ** 2) % 360.0 * 2.0
    i = np.floor(hue).astype(np.intp)
    f = (hue - i)[..., None]
    rgb = (_VIVID[i % 720] * (1.0 - f) + _VIVID[(i + 1) % 720] * f) * (0.20 + 0.80 * level**1.4)[..., None]
    light = rgb.mean(axis=2, keepdims=True)  # hues of two primaries give more light than hues of one: even that out in part
    rgb = np.minimum(rgb * (np.median(light, axis=0) / light) ** 0.6, 1.0)
    white = np.array([1.0, 0.92, 0.80])
    # The way from cyan to rose crosses dim blue. A wire that crosses the threshold goes by way of pale silver.
    pale = 0.8 * np.sin(np.pi * np.clip(rel / _HUE_REL[1], 0.0, 1.0))[..., None] ** 2
    violet = _ss(_HUE_REL[3], _HUE_REL[4], rel) * (1.0 - _ss(_HUE_REL[4], _HUE_REL[5], rel))
    pale = pale + 0.25 * violet[..., None]  # blue-violet alone is dim: lift it a little
    rgb = rgb + (rgb.mean(axis=2, keepdims=True) / white.mean() * white - rgb) * pale
    core = _ss(0.72, 1.0, level)[..., None] * 0.55  # a white-hot core on the runner itself
    return (rgb + (white - rgb) * core).reshape(-1, 3).astype(np.float32)


_PALETTE = _palette()


def _h01(tag: str, k: int) -> float:
    """Hash of a slot counter to [0, 1). The counter is unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(f"{tag}:{k}".encode(), digest_size=8).digest(), "big") / 2.0**64


def _plateau(k: int) -> float:
    h = _h01("law", k)
    return _PLATEAUS[int(np.searchsorted(_PLATEAU_P, h))]


def _dial(topo: dict[str, Any], tt: float, wild: float) -> np.ndarray:
    """How wild the law is for each oscillator at time tt: 0 is the quintic polynomial, 1 the largest share of sine.

    The law rests, then turns. A turn starts at a hashed place and crosses the venue in _SWEEP_S seconds, so a camp
    gives way wire by wire and not all at once.
    """
    k = math.floor(tt / _EPOCH_S)
    d0, d1 = _plateau(k), _plateau(k + 1)
    turn_s = 10.0 + 16.0 * abs(d1 - d0)  # a few seconds for each camp the turn makes or ends
    a = 2.0 * math.pi * _h01("turn", k)
    origin = 1.2 * topo["radius"] * np.array([math.cos(a), math.sin(a)])
    late = _SWEEP_S * np.minimum(np.linalg.norm(topo["plan"] - origin, axis=1) / (2.6 * topo["radius"]), 1.0)
    end = _EPOCH_S - _SWEEP_S  # every wire has finished the turn when the epoch ends
    return wild * (d0 + (d1 - d0) * _ss(end - turn_s, end, tt - k * _EPOCH_S - late))


def _cycles(dial: np.ndarray) -> np.ndarray:
    """Amplitude each camp holds: camp 0 on the cycle at 2, the others on their own cycle or sliding to the camp below."""
    out = [np.full_like(dial, 2.0)]
    for j in range(_CAMPS):
        own = np.interp(dial, np.linspace(0.0, 1.0, len(_ATTRACT)), _ATTRACT[:, j])
        out.append(own + (out[-1] - own) * _ss(0.0, 1.0, (_DIAL_AT[j] - dial) / _BAND))
    return np.stack(out, axis=1)


def _wire_runs(p: np.ndarray, idx: np.ndarray) -> list[np.ndarray]:
    """Cut one controller's wire, in LED order, into runs between hairpin turns and breaks."""
    n = len(p)
    if n < 3:
        return [np.arange(n)]
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    gap = np.maximum(np.diff(idx), 1.0)
    pitch = max(float(np.median(d / gap)), 1e-9)
    cut = np.zeros(n, dtype=bool)
    cut[1:] = (gap > 12.0) | (d > pitch * (1.8 * gap + 8.0))  # missing LEDs are bridged, a real jump is not
    piece = np.cumsum(cut)
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(p, ((2, 2), (0, 0)), mode="edge"), 5, axis=0), axis=-1)
    near, far = 2, 7  # the wire's direction before and after an LED, taken over five LEDs on each side
    brk = cut.copy()
    if n > 2 * far:
        k = np.arange(far, n - far)
        a, b = smooth[k - near] - smooth[k - far], smooth[k + far] - smooth[k + near]
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        ok = (piece[k - far] == piece[k + far]) & (na > 1.5 * pitch) & (nb > 1.5 * pitch)
        turn = np.where(ok, np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", a, b) / np.maximum(na * nb, 1e-12), -1.0, 1.0))), 0.0)
        for j in np.argsort(-turn, kind="stable"):
            if turn[j] <= 110.0:
                break
            if not brk[max(0, k[j] - far) : k[j] + far + 1].any():
                brk[k[j]] = True
    edges = np.unique(np.concatenate([[0], np.flatnonzero(brk), [n]]))
    runs: list[np.ndarray] = []
    for a0, b0 in zip(edges[:-1], edges[1:]):
        run = np.arange(a0, b0)
        if runs and not cut[a0] and min(len(run), len(runs[-1])) < 6:  # a stub joins the run before it
            runs[-1] = np.concatenate([runs[-1], run])
        else:
            runs.append(run)
    return runs


def _build(pts: np.ndarray, ctrl: np.ndarray, order: np.ndarray, key: bytes) -> dict[str, Any]:
    n = len(pts)
    p64 = pts.astype(np.float64)
    tree = cKDTree(p64)
    near = tree.query(p64, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0

    # ── Wires: every controller's LEDs in wire order, cut into runs ──
    runs: list[tuple[int, np.ndarray]] = []
    for c in np.unique(ctrl):
        members = np.flatnonzero(ctrl == c)
        members = members[np.argsort(order[members], kind="stable")]
        runs += [(int(c), members[r]) for r in _wire_runs(p64[members], order[members].astype(np.float64))]
    lengths = np.array([len(r) for _, r in runs])
    proper = lengths >= 6
    typical = float(np.median(lengths[proper])) if proper.any() else float(max(1, lengths.max()))

    # ── Circuits: the two controllers that hold the longest unbroken runs, if they stand out from the strands ──
    circuits: list[int] = []
    by_len = sorted({c: max(len(r) for cc, r in runs if cc == c) for c in np.unique(ctrl)}.items(), key=lambda kv: -kv[1])
    for c, longest in by_len[: max(0, min(2, len(by_len) - 1))]:
        if longest >= max(48.0, 2.5 * typical):
            circuits.append(int(c))
    on_circuit = np.isin(ctrl, circuits)

    # ── The crowd: its middle, and the plane it spreads in ──
    crowd = p64[~on_circuit] if (~on_circuit).any() else p64
    mid = np.median(crowd, axis=0)
    reach = np.linalg.norm(crowd - mid, axis=1)
    core = crowd[reach <= 2.5 * max(float(np.median(reach)), 1e-9)]
    _, vec = np.linalg.eigh(np.cov((core - mid).T) + 1e-12 * np.eye(3)) if len(core) > 3 else (None, np.eye(3))
    axes = vec[:, [2, 1]].T  # the two directions in which the crowd is widest
    axes = axes * np.where(axes[np.arange(2), np.abs(axes).argmax(axis=1)] < 0.0, -1.0, 1.0)[:, None]
    plan = (p64 - mid) @ axes.T
    radius = max(float(np.median(np.linalg.norm((core - mid) @ axes.T, axis=1))), pitch)
    place = _ARMS * np.arctan2(plan[:, 1], plan[:, 0]) / (2.0 * math.pi) + _TWIST * np.linalg.norm(plan, axis=1) / radius

    # ── Oscillators: each run off the circuits, long ones cut to the typical length ──
    strand_len = float(np.median([len(r) for c, r in runs if c not in circuits and len(r) >= 6] or [typical]))
    system = np.full(n, -1, dtype=np.intp)
    along = np.zeros(n)  # 0 at the foot of the wire, 1 at its far end
    rose = cKDTree(p64[ctrl == circuits[0]]) if circuits else None
    centre: list[np.ndarray] = []
    owner: list[int] = []  # the controller of each oscillator
    for c, run in runs:
        if c in circuits or len(run) < 6:
            continue
        for part in np.array_split(run, max(1, int(round(len(run) / (1.6 * strand_len) + 0.3)))):
            # The foot is the end nearer the rose circuit, so a wire throws its light away from the passing pulse.
            flip = rose is not None and rose.query(p64[part[-1]])[0] < rose.query(p64[part[0]])[0]
            along[part] = np.linspace(1.0, 0.0, len(part)) if flip else np.linspace(0.0, 1.0, len(part))
            system[part] = len(centre)
            centre.append(p64[part].mean(axis=0))
            owner.append(c)
    stray = np.flatnonzero((system < 0) & ~on_circuit)
    if len(centre) == 0 and len(stray):  # no proper run at all: the whole venue is one oscillator
        system[stray], along[stray] = 0, np.linspace(0.0, 1.0, len(stray))
        centre.append(p64[stray].mean(axis=0))
        owner.append(-1)
    elif len(stray):  # a stub glows with the nearest wire
        homed = np.flatnonzero(system >= 0)
        j = homed[cKDTree(p64[homed]).query(p64[stray])[1]]
        system[stray], along[stray] = system[j], along[j]
    count = len(centre)
    centres = np.array(centre).reshape(-1, 3)
    plan_c = (centres - mid) @ axes.T
    place_c = _ARMS * np.arctan2(plan_c[:, 1], plan_c[:, 0]) / (2.0 * math.pi) + _TWIST * np.linalg.norm(plan_c, axis=1) / radius

    # ── Each LED's two offsets in beats: the light passes it once on the way out and once on the way back ──
    out_at = 0.5 * along
    back_at = 1.0 - 0.5 * along
    for slot, c in enumerate(circuits):
        members = np.flatnonzero(ctrl == c)
        members = members[np.argsort(order[members], kind="stable")]
        if slot == 0 and count:
            # The rose pulses are the crowd's own arms of phase where they cross this wire, kept moving one way.
            step = (np.diff(place[members]) + 0.5) % 1.0 - 0.5
            sense = 1.0 if step.sum() >= 0.0 else -1.0
            phase = sense * np.concatenate([[0.0], np.cumsum(np.clip(sense * step, 1.0 / 160.0, 1.0 / 24.0))]) + place[members[0]]
        else:
            # The cyan pulses are two arms of phase that turn round the middle of this circuit's own wire.
            own = p64[members] - np.median(p64[members], axis=0)
            flat = own @ np.linalg.eigh(np.cov(own.T) + 1e-12 * np.eye(3))[1][:, [2, 1]]
            far = np.linalg.norm(flat, axis=1)
            phase = np.arctan2(flat[:, 1], flat[:, 0]) / math.pi + 0.5 * far / max(float(np.median(far)), pitch)
        system[members] = count + slot
        out_at[members] = back_at[members] = phase

    counts = np.asarray(tree.query_ball_point(p64, 6.0 * pitch, return_length=True), dtype=np.float32)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    return {
        "key": key,
        "ref": (None, None, None),
        "count": count,
        "system": system,
        "out_at": (out_at % 1.0).astype(np.float32),
        "back_at": (back_at % 1.0).astype(np.float32),
        "plan": plan_c,
        "place": place_c % 1.0,
        "scatter": np.arange(count) * _PHI % 1.0,
        "lift": np.where(on_circuit, np.float32(_LIFT), np.float32(0.0)),
        "span": np.where(on_circuit, np.float32(1.0 - _LIFT), np.float32(1.0)),
        "radius": radius,
        "fixed": np.array([2.0, 1.0][: len(circuits)]),  # amplitude of the cycle each circuit carries
        "gain255": (np.clip(excess**-1.5, 0.1, 1.0) * np.float32(255.0))[:, None],
        "fixtures": [np.flatnonzero(np.array(owner) == c) for c in np.unique(owner)],
        "gusts": {},
    }


def _gust(topo: dict[str, Any], kind: int, n: int, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slot n of one kind of gust: when it kicks each wire and to what amplitude, and its one soft kick."""
    hit = topo["gusts"].get((kind, n, reach))
    if hit is not None:
        return hit
    plan, radius, count = topo["plan"], topo["radius"], topo["count"]

    def h(tag: str) -> float:
        return _h01(f"gust{kind}{tag}", n)

    def at(tag: str) -> np.ndarray:
        """Distance of every wire from one hashed wire."""
        return np.linalg.norm(plan - plan[int(h(tag) * count)], axis=1)

    start = (n + 0.1 + 0.6 * h("t")) * _GUST_S[kind]
    fixture = topo["fixtures"][int(h("f") * len(topo["fixtures"]))] if count else np.zeros(0, dtype=np.intp)
    # A gust over one fixture starts at one of its own wires, so the outlying fixtures get gusts as often as the
    # forest's controllers do.
    dist = np.linalg.norm(plan - plan[fixture[int(h("c") * len(fixture))]], axis=1) if kind == 3 and count else at("c")
    when = start + np.minimum(dist / (radius / 1.6), 6.0)  # the gust spreads from its middle
    again = np.full(count, np.inf)
    seed_again = np.full(count, 2.0)
    if kind == 2:  # over the whole venue: three sites, each sends its neighbourhood toward one amplitude
        pull = np.stack([1.0 / (np.square(at(f"s{k}")) + (0.25 * radius) ** 2) ** 2 for k in range(3)])
        # The three amplitudes lie far apart, so the wild law shows three camps and not one blend. The lower basins
        # get more of them, so the camp on the cycle every law keeps stays the largest.
        seed = _SEED_LO + _SEED_SPAN * ((((h("v") + np.arange(3) / 3.0) % 1.0) ** 1.6) @ pull) / pull.sum(axis=0)
        # Each wire lands a little off its neighbours, so two camps meet as mingled wires and not along an edge.
        seed = np.clip(seed + 1.8 * ((topo["scatter"] + h("j")) % 1.0 - 0.5), _SEED_LO, _SEED_LO + _SEED_SPAN)
    elif kind == 3:  # one whole fixture: hardest at one of its wires, back to the cycle at 2 at its far end
        size = (float(dist[fixture].max()) * (0.8 + 0.4 * h("r")) + radius * 0.1) * min(reach, 1.0)
        seed = _SEED_LO + (1.2 + 5.2 * h("v")) * np.clip(1.0 - dist / max(size, 1e-9), 0.0, 1.0)
        kicked = np.isin(np.arange(count), fixture) & (dist < size)
        # A wire this gust does not reach keeps seed 2, since a kick that never lands still fills a slot.
        when, seed = np.where(kicked, when, np.inf), np.where(kicked, seed, _SEED_LO)
    else:
        size = radius * (0.45 + 0.45 * h("r")) * (1.0 + 0.5 * kind) * reach
        # Hardest in the middle of the gust, so the patch scatters into rings of different tempo and hue.
        seed = _SEED_LO + _SEED_SPAN * h("v") ** 0.7 * np.clip(1.0 - dist / max(size, 1e-9), 0.0, 1.0)
        when = np.where(dist < size, when, np.inf)
        if kind == 0 and count and h("soft") < 0.3 and dist.min() < size:  # one wire near the rim is kicked too softly
            k = int(np.argmin(np.abs(dist - 0.85 * size)))
            seed[k] = 0.9
            again[k], seed_again[k] = when[k] + _SOFT_AFTER_S, 2.0 + 6.0 * h("w")
    if len(topo["gusts"]) > 96:
        topo["gusts"].clear()
    hit = topo["gusts"][(kind, n, reach)] = (when, seed, again, seed_again)
    return hit


def _amplitudes(topo: dict[str, Any], tt: float, wild: float, reach: float) -> np.ndarray:
    """Amplitude of every oscillator at time tt, from its last five kicks."""
    when, seed = [], []
    for kind in range(len(_GUST_S)):
        now = math.floor(tt / _GUST_S[kind])
        for n in range(now - _GUST_BACK[kind] + 1, now + 1):
            w, s, w2, s2 = _gust(topo, kind, n, reach)
            when += [w, w2] if kind == 0 else [w]
            seed += [s, s2] if kind == 0 else [s]
    age = tt - np.stack(when, axis=1)
    age = np.where(age >= 0.0, age, np.inf)
    last = np.argsort(age, axis=1)[:, :5]  # newest first
    rows = np.arange(len(age))[:, None]
    age, seed = age[rows, last], np.stack(seed, axis=1)[rows, last]
    # A kicked wire returns to the attracting cycle of its basin: its camp, which slides when its cycle is cancelled.
    # A gust holds a wire for 5 s first. Below the repelling cycle at 1 the basin is rest, and the hold is 3 s.
    camp = np.take_along_axis(_cycles(_dial(topo, tt, wild)), np.clip(np.floor((seed - 1.0) / 2.0), 0, _CAMPS).astype(np.intp), axis=1) * (seed >= 1.0)
    hold = _PUSH_S + np.where(seed < 1.0, 3.0, 5.0)
    path = camp + (seed - camp) * (1.0 - _ss(0.0, 1.0, (age - hold) / (2.0 + 1.2 * np.abs(seed - camp))))
    amp = path[:, -1]
    for k in range(3, -1, -1):  # each newer kick pushes the wire off the path it was on
        amp = amp + (path[:, k] - amp) * _ss(0.0, _PUSH_S, age[:, k])
    return amp


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Two Rhythms onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    wild = float(np.clip(params.get("wild", DEFAULTS["wild"]), 0.0, 1.0))
    reach = round(float(np.clip(params.get("gusts", DEFAULTS["gusts"]), 0.0, 1.5)) / 0.6, 3)
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))

    topo = _LIVE.get("topo")
    ids = getattr(ctx, "controller_ids", None)
    order = getattr(ctx, "led_indices", None)
    ref = (xyz, ids, order)
    # The engine passes the same arrays for every frame of a scene, so hashing them every frame is waste.
    if topo is None or any(a is not b for a, b in zip(topo["ref"], ref)):
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        wired = ids is not None and order is not None and len(ids) == n and len(order) == n
        ctrl = np.unique(np.asarray(ids, dtype=object).astype(str), return_inverse=True)[1] if wired else np.zeros(n, dtype=np.intp)
        order = np.asarray(order, dtype=np.int64) if wired else np.arange(n, dtype=np.int64)
        key = hashlib.blake2b(pts.tobytes() + ctrl.astype(np.int32).tobytes() + order.tobytes(), digest_size=8).digest()
        if topo is None or topo["key"] != key:
            topo = _LIVE["topo"] = _build(pts, ctrl, order, key)
        topo["ref"] = ref

    # ── The amplitude of every oscillator. The circuits carry the two cycles that never change. ──
    count = topo["count"]
    amp = np.concatenate([_amplitudes(topo, tt, wild, reach) if count else np.zeros(0), topo["fixed"]])

    # ── Beat: an oscillator on a cycle keeps that cycle's beat. Between two cycles it shows both, each fainter. ──
    kick, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    wake, _, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    # Short cycles jump first on high notes. Longer ones carry the beat into the phrase.
    fast = _BEAT_S[0] / _BEAT_S
    beat = np.array([math.fmod(tt / s, 1.0) for s in _BEAT_S])
    beat += fast * (0.021 * kick + 0.02 * treble) + (1.0 - fast) * (0.038 * wake + 0.02 * swell) + 0.01 * swell
    k = np.clip(np.searchsorted(_TEETH, amp), 1, len(_TEETH) - 1)
    lean = _ss(0.2, 0.8, (amp - _TEETH[k - 1]) / (_TEETH[k] - _TEETH[k - 1]))
    lean = np.where(amp < 1.0, 0.0, lean)  # below the repelling cycle there is its beat, fading, and then rest
    steady = np.where(amp < 1.0, _ss(0.2, 0.9, amp), 1.0)
    place = np.concatenate([topo["place"], np.zeros(len(topo["fixed"]))])  # in step, but each in its own place on the arms
    per_system = np.empty((len(amp), 5), dtype=np.float32)
    per_system[:, 0] = (beat[k - 1] - place) % 1.0
    per_system[:, 1] = (beat[k] - place) % 1.0
    per_system[:, 2] = steady * (1.0 - lean)
    per_system[:, 3] = steady * lean
    hue = np.interp(amp, _S, _HUE_OF)
    per_system[:, 4] = np.rint((hue - _HUE_LO) * ((_HUE_ROWS - 1) / (_HUE_HI - _HUE_LO))) * _LEVELS

    # ── Light: where each LED sits behind its wire's runner, on the way out and on the way back ──
    mine = per_system.take(topo["system"], axis=0)
    level = np.float32(_BODY) * (np.float32(1.0) - mine[:, 2] - mine[:, 3])  # without a beat a wire glows evenly
    for col in (0, 1):
        out = mine[:, col] - topo["out_at"]
        out -= np.floor(out)
        back = mine[:, col] - topo["back_at"]
        back -= np.floor(back)
        level += mine[:, col + 2] * np.maximum(_PROFILE.take((out * np.float32(1023.0)).astype(np.intp)), _PROFILE.take((back * np.float32(1023.0)).astype(np.intp)))
    bass, _, _ = params.get("_audio", (0.0, 0.0, 0.0))
    if bass:
        level += level * (1.0 - level) * np.float32(0.09 * bass)
    level = topo["lift"] + topo["span"] * level
    rgb = _PALETTE.take(mine[:, 4].astype(np.intp) + (level * np.float32(_LEVELS - 1)).astype(np.intp), axis=0)

    # ── Dense-cluster damping and a clean dark floor ──
    rgb = np.minimum(rgb * topo["gain255"], np.float32(255.0))
    rgb = np.where(rgb < 3.0, np.float32(0.0), np.maximum(rgb, np.float32(6.0)))  # channels never rest in the dither band
    if as_f32:
        return rgb.astype(np.float32, copy=False)
    return np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)
