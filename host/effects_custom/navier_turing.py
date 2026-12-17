"""Whirlpool Engine: a pool of dye that computes, one whirlpool at a time.

Source: github.com/openai/math, family 376, "Universal computation in forced Navier-Stokes flows"
(read as raw research data, 2026-12-11. Main paper: "A Fixed Particle Test for Computation in a Forced
Viscous Flow", 2026-09-27. These manuscripts are machine-written and not yet checked by outsiders).

What the result unlocks. A viscous fluid was the model of a thing that forgets: friction smooths out
whatever is stirred into it. The manuscript claims a smooth stirring force on a plain flat box of
viscous fluid, starting from rest, that makes the fluid run any Turing machine, so that one marked
particle enters one fixed region exactly when the machine halts. If that holds, no algorithm can tell
for every such force whether a drop of stirred fluid will ever reach a given place: prediction of a
forced viscous flow has a limit in principle. It gives no practical fluid computer (the code lives in
exact positions and tolerates no disturbance) and it says nothing about blow-up.

What each part of the picture is.
  * The pool. The venue is a tank of dyed fluid. Each machine state has a home point in it (in the
    proof each state owns a box of the plane). Each home holds one drop of ink in deep blue water,
    with rings of light and deep ink inside it, as when a marbler drops ink into water. Each new
    computation drops fresh ink, and its rings spread outward into a new pattern. That clean state
    lasts a few seconds.
  * One whirlpool per machine step. The proof turns each instruction of the machine into one smooth
    volume-preserving motion that runs from rest to rest. Here it is an eddy: a ball of space turns
    about its own axis, fastest at its core and not at all at its rim, and stops. It winds the dye
    into spiral arms. Two spokes of foam (the ink at full drive) cross each eddy, with thin ink and blue
    water between them, and the turn winds them too, so the arms show from any side. A real small Turing
    machine runs underneath, and the same instruction always turns the same eddy, because the proof
    builds one fixed motion per instruction.
  * The drop. One gold ball is the designated particle. Each eddy carries it by half a turn from the
    home of the old state to the home of the new one, or holds it in its eye when the state stays.
    Its heart is white while the machine reads a 1.
  * The gate. Before a step the fluid reads where the drop is and selects one motion (in the proof, a
    recorder pulse and then a gate). Here the foam spokes of the eddy that is about to turn come up
    first, straight, through the place where the drop sits.
  * The force. The force is the same for every branch: it never knows which instruction the fluid
    will pick. Here it is two beats per step that close in on the pool from outside, along the
    blue outlying wires, which light up green as the beats pass, the same every step. Steps get longer
    as a computation goes on, as in the proof, where later gates are finer and pay for it with time.
  * The detector. One fixture set apart from the pool (on the mapped venue, the tent) is the fixed
    region. It holds only a faint ink of its own, and the drop never enters it unless the machine
    halts. Most computations are short, so a halt comes about every half minute. Then the last eddy
    reaches across, sets the drop there, and gold fills the fixture from that point.
  * Nothing is erased. A flow can always be run backward, and the proof keeps a record of every step
    so that it stays so. After each computation the eddies un-turn in reverse order, the arms unwind
    to clean cells and the drop goes home. This un-stirring is this mode's staging of that
    invertibility. The manuscript itself only runs forward. A machine that does not halt runs out its
    window and un-stirs with no gold: nobody could have known.
  * Between pulses the fluid of the proof is exactly at rest. Here finished eddies keep a slight creep
    so the site never freezes. The drop is carried by the exact motion.

Colour (OKLCh, linear light, the controllers run with gamma off). Dye cannot mix in an invertible
flow. Cells only interleave, so hue changes by rotation along one arc and never by a blend through
grey. The inks are three greens 360/phi^6 = 20.1 degrees apart: deep emerald, bright jade and
blue-green, from about 143 to 189 degrees of OKLab hue, the colour of a dye that marks water. The
four homes share them, so one ink comes twice. The three inks differ in value as well as hue (deep
emerald at half the drive of jade, blue-green at four fifths), so the arms the eddies wind from them
read by value. The water is deep blue at 255 degrees and about 30% drive: a far neighbour of the
greens, never their own family, and never near black on a dim rig. The foam of a turning arm is its
ink at full drive. Inside a drop the rings and the light or deep core give it texture. Every ink is
brought toward one OKLab lightness before its value is set.
The detector rests faintly at the sea-green end of the arc, 186 degrees. Gold at 84 degrees, the warm hue
the pool never holds, is kept for the two things the theorem is about: the drop, and the detector
after a halt. Gold runs at full drive only. The wake behind the drop leaves gold at once through
coral to rose.

Golden ratio. Eddy axes are points of a Fibonacci sphere, so they point every way and no two eddies
turn alike. An eddy that keeps its drop turns by twice the golden angle. Inks step by 360/phi^6 and
their key shifts by 1/phi^3 of its small range per computation. Turn times grow by phi every 13 steps, the
un-stir runs phi times faster than the stir, and the creep of the eddies uses periods in ratio phi.

Nothing loops. Machines, inputs and inks come from a hash of the wall-clock slot number, so no
evening repeats another. `LEDMAP_T0` pins the clock. All time is reduced in float64 before any
float32 cast. The mode reads no viewpoint and no camera: every form is a ball or a cell in space.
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

NAME = "Whirlpool Engine"
DESCRIPTION = (
    "A pool of dye that computes. Slow whirlpools turn one at a time, wind the colours into spiral arms and "
    "hand one golden drop from one to the next, while a real small Turing machine runs underneath. When the "
    "machine halts the drop is carried into the tent, the tent turns gold, and the whole pool un-stirs. Some "
    "machines never halt, and no evening repeats another."
)
DEFAULTS = {
    "speed": 1.0,
    "drop": 1.0,
    "beat": 0.6,
    "detector": 0.8,
}

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_GOLDEN = 2.0 * math.pi / _PHI**2  # the golden angle, 137.5 degrees
# Costly caches live here, not in ctx.state: Studio clears ctx.state each time a controller drops or returns.
_LIVE: dict[str, Any] = {}

_SLOT_S = 610.0  # one slot of the wall clock holds about eight whole computations
_TURN_S = 4.5  # an eddy's first turn, from rest to rest
_GATE_S = 1.6  # the gate glows for this long before its eddy turns
_REST_S = 0.6
_HALT = 4  # index of the halting state's home, after the four state homes
_INK_STEP = 360.0 / _PHI**6  # 20.1 degrees between the three inks
_DEEP = 0.7  # level of the deep rings inside a drop of ink, against the light ones
_INK = 1.1  # a resting drop of ink at full drive (the deep emerald drop at half of it)
_WATER = 0.3  # the water between the drops: deep blue at this drive, so the green drops and their arms stand on it
_WATER_HUE = 255.0
_VALUES = (0.5, 1.0, 0.8)  # deep emerald, bright jade, blue-green: two to one in value, so the arms read
_RING = 0.6  # spacing of the rings of ink round a home, in units of the pool's size
_REST_HUE = 186.0  # the detector rests at the sea-green end of the arc
_CREEP = 0.035  # how far a finished eddy keeps creeping, as a share of its turn
_WAVE = 0.55  # spacing of the force beats, in units of the pool's size
_FLAT = 1.5  # how much an eddy axis that lies flat is preferred to an upright one
_FINE = 10.0  # dye drawn out by more than this factor is too fine for the strands, and blurs
_BLUR = 8.0  # dye that moves faster than this many LED spacings a second blurs as well
_TROUGH = 0.3  # how far the dye between two arms sinks
_SHADE = 0.3  # each newer eddy leaves the arms of an older one this share of their strength
_LUT = 512

_RGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LMS_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _wheel(lightness: float, lift: float) -> np.ndarray:
    """Two turns of the hue circle at half-degree steps of OKLab hue, as linear RGB.

    Each colour is the most saturated light the LEDs can make at that hue. Hues lighter than
    `lightness` are driven lower, so cyan does not outshine violet. Hues darker than `lift` (the blues)
    take a little white until they reach it, so a blue cell is as present as a cyan one.
    Two turns, so a hue between 0 and 720 degrees needs no wrapping.
    """
    t = np.linspace(0.0, 6.0, 4320, endpoint=False)
    rgb = np.clip(np.abs((t[:, None] + np.array([0.0, 4.0, 2.0])) % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    lab = np.cbrt(rgb @ _RGB_LMS.T) @ _LMS_LAB.T
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    tint = np.linspace(0.0, 0.5, 51)[:, None, None]
    light = (np.cbrt((rgb + tint * (1.0 - rgb)) @ _RGB_LMS.T) @ _LMS_LAB.T)[:, :, 0]
    rgb = rgb + tint[np.argmax(light >= np.minimum(lift, light[-1]), axis=0), 0] * (1.0 - rgb)
    rgb = rgb * np.minimum(1.0, (lightness / lab[:, 0]) ** 3)[:, None]  # OKLab lightness is the cube root of light
    grid = np.arange(720) * 0.5
    turn = np.stack([np.interp(grid, hue, rgb[:, c], period=360.0) for c in range(3)], axis=1)
    return np.concatenate([turn, turn]).astype(np.float32)


_VIVID = np.ascontiguousarray(_wheel(0.86, 0.62).T)  # one long row per colour channel
_FULL = _wheel(2.0, 0.0)  # no limits: accents run at full drive
_FOAM = np.ascontiguousarray((_FULL + 0.08 * (1.0 - _FULL)).T)  # every hue at full drive with a touch of white
_GOLD = _FULL[int(84.0 * 2)]
_WHITE_GOLD = (0.6 * _GOLD + 0.4 * np.array([1.0, 0.9, 0.7])).astype(np.float32)
_WAKE = _FULL[[int(h * 2) for h in (84.0, 62.0, 40.0, 22.0, 5.0)]]  # gold, amber, coral, red rose, rose

# Known machines, as {(state, symbol): (next state, written symbol, head move)}. State -1 is the halting state.
_BB2 = {(0, 0): (1, 1, 1), (0, 1): (1, 1, -1), (1, 0): (0, 1, -1), (1, 1): (-1, 1, 1)}  # busy beaver, halts at step 6
_SUCC = {(0, 0): (-1, 1, 1), (0, 1): (0, 1, 1)}  # unary successor: runs to the end of its input and halts
_BB4 = {(0, 0): (1, 1, 1), (0, 1): (1, 1, -1), (1, 0): (0, 1, -1), (1, 1): (2, 0, -1), (2, 0): (-1, 1, 1), (2, 1): (3, 1, -1), (3, 0): (3, 1, 1), (3, 1): (0, 0, 1)}  # 107 steps: never halts in its window
_KNOWN = ((2, _BB2), (4, _BB4), (1, _SUCC))


def _ss(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _ease(x: float) -> float:
    u = min(max(x, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _h01(*key: Any) -> float:
    """Hash of integer counters to [0, 1). The counters are unbounded, so the sequence has no cycle."""
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "big") / 2.0**64


def _machine(tag: tuple) -> tuple[int, dict, list[int]]:
    """A Turing machine and its input word for one computation: a known machine, or a random table."""
    if _h01("known", tag) < 0.25:
        states, table = _KNOWN[int(_h01("which", tag) * len(_KNOWN))]
        return states, table, [1] * (2 + int(_h01("len", tag) * 4.0)) if table is _SUCC else []
    word = [int(_h01("w", tag, i) < 0.5) for i in range(int(_h01("len", tag) * 5.0))]
    states = 2 + int(_h01("n", tag) * 3.0)
    table = {}
    for q in range(states):
        for a in (0, 1):
            e = (tag, q, a)
            nxt = -1 if _h01("halt", e) < 0.9 / (2 * states) else int(_h01("next", e) * states)
            table[(q, a)] = (nxt, int(_h01("write", e) < 0.6), 1 if _h01("move", e) < 0.5 else -1)
    return states, table, word


def _run(table: dict, word: list[int], cap: int) -> tuple[list[tuple], bool]:
    """Run the machine for at most `cap` steps. Each step is (state, read symbol, next state, head move)."""
    tape = dict(enumerate(word))
    q, head, steps = 0, 0, []
    while q >= 0 and len(steps) < cap:
        a = tape.get(head, 0)
        nxt, b, move = table[(q, a)]
        steps.append((q, a, nxt, move))
        tape[head] = b
        head += move
        q = nxt
    return steps, q < 0


def _core(slot: int) -> list[dict[str, Any]]:
    """The computations of one slot, with every time in seconds from the slot's start. It depends on the slot number only."""
    hit = _LIVE.setdefault("core", {}).get(slot)
    if hit is not None:
        return hit
    comps: list[dict[str, Any]] = []
    t = 0.0
    while t < _SLOT_S - 40.0:
        c = len(comps)
        want_halt = _h01("want", slot, c) < 0.8
        cap = 2 + int(_h01("cap", slot, c) * 3.0)
        for draw in range(48):
            states, table, word = _machine((slot, c, draw))
            steps, halted = _run(table, word, cap)
            # At least three different instructions (or all different in a short run), none three times running.
            varied = len({s[:2] for s in steps}) >= min(3, len(steps)) and not any(steps[k][:2] == steps[k + 1][:2] == steps[k + 2][:2] for k in range(len(steps) - 2))
            if halted == want_halt and len(steps) >= (2 if halted else cap) and varied:
                break
        # Three green inks, far from gold, on four homes. Which home takes which ink changes each time.
        order = [k % 3 for k in sorted(range(4), key=lambda j: _h01("ink", slot, c, j))]
        walk = (slot * 8 + c) / _PHI**3 % 1.0
        key = 143.0 + 4.0 * (1.0 - abs(2.0 * walk - 1.0))
        hues = [key + _INK_STEP * order[j] for j in range(4)] + [_REST_HUE]
        vals = [_VALUES[order[j]] for j in range(4)] + [0.6]
        # Each cell starts with a light core or a deep one. The detector's own cell always has a light core.
        cores = [1.0 if _h01("core", slot, c, j) < 0.5 else -1.0 for j in range(4)] + [1.0]
        # The home of each machine state. The first state lives where the drop always starts.
        homes = [0] + sorted(range(1, 4), key=lambda j: _h01("home", slot, c, j))
        start = t
        t += 2.4  # the cells lie clean, and take this computation's inks
        eddies = []  # home from, home to, instruction, head move, symbol read, t0, t1
        for n, (q, a, nxt, move) in enumerate(steps):
            t += _GATE_S
            dur = _TURN_S * _PHI ** (n / 13.0) * (1.4 if nxt < 0 else 1.0)  # the eddy that reaches the detector is the slowest
            eddies.append([homes[q], _HALT if nxt < 0 else homes[nxt], 2 * q + a, move, a, t, t + dur])
            t += dur + _REST_S
        fwd_end = t + (6.0 if halted else 3.0)
        t = fwd_end
        for e in reversed(eddies):  # the un-stir: last eddy first, phi times faster
            e += [t, t + (e[6] - e[5]) / _PHI]
            t = e[8] + 0.15
        t += 0.6
        # Force beats: two per step while the flow runs forward, then backward. Each computation nets a whole number.
        rate = 2.0 / (_GATE_S + _TURN_S + _REST_S)
        gain = rate * (fwd_end - start)
        comps.append({
            "start": start, "end": t, "fwd_end": fwd_end, "halted": halted, "hues": np.array(hues), "vals": np.array(vals), "cores": np.array(cores),
            "phase": 2.0 * math.pi * _h01("phase", slot, c),  # where the rings of fresh ink lie round each home
            "eddies": eddies, "times": np.array([e[5:9] for e in eddies]), "beat": (rate, gain - round(gain - rate * _PHI * (t - fwd_end))),
        })  # fmt: skip
    scale = _SLOT_S / t
    for comp in comps:
        for k in ("start", "end", "fwd_end"):
            comp[k] *= scale
        comp["times"] *= scale
        comp["plain"] = comp["times"].tolist()
        comp["beat"] = (comp["beat"][0] / scale, comp["beat"][1])
    cache = _LIVE["core"]
    if len(cache) > 6:
        cache.clear()
    cache[slot] = comps
    return comps


def _fib(i: int) -> np.ndarray:
    """Point i of a 21-point Fibonacci sphere."""
    z = 1.0 - 2.0 * (i % 21 + 0.5) / 21.0
    r = math.sqrt(1.0 - z * z)
    return np.array([r * math.cos(_GOLDEN * i), z, r * math.sin(_GOLDEN * i)])


def _rot(v: np.ndarray, k: np.ndarray, ang: float) -> np.ndarray:
    return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * float(k @ v) * (1.0 - math.cos(ang))


def _turned(times: np.ndarray, ts: float) -> np.ndarray:
    """How far each eddy has turned, 0 to 1. Each runs from rest to rest, forward and then back."""
    fwd = np.clip((ts - times[:, 0]) / (times[:, 1] - times[:, 0]), 0.0, 1.0)
    back = np.clip((ts - times[:, 2]) / (times[:, 3] - times[:, 2]), 0.0, 1.0)
    return fwd * fwd * (3.0 - 2.0 * fwd) * (1.0 - back * back * (3.0 - 2.0 * back))


def _build_topology(pts: np.ndarray, groups: np.ndarray | None) -> dict[str, Any]:
    n = len(pts)
    p64 = pts.astype(np.float64)
    tree = cKDTree(p64)
    near = tree.query(p64, k=2)[0][:, 1] if n > 1 else np.zeros(1)
    pitch = float(np.median(near[near > 1e-6])) if np.any(near > 1e-6) else 1.0
    centre = np.median(p64, axis=0)
    dist = np.linalg.norm(p64 - centre, axis=1)
    tank = dist <= np.percentile(dist, 60.0)  # the pool: the nearer three fifths of the venue
    size = max(0.85 * float(np.sqrt(np.mean(np.square(dist[tank])))), 4.0 * pitch if n > 1 else 1.0)  # the pool's scale

    # The detector: the fixture that stands most apart from the pool. Each controller scores by its LED count, by how
    # few LEDs of other controllers lie among its own, by how much of it lies outside the pool, and by how near it is.
    det = np.zeros(n, dtype=bool)
    if groups is not None and len(np.unique(groups)) > 1:
        hood = tree.query_ball_point(p64, 10.0 * pitch)
        own = np.array([np.all(groups[h] == groups[i]) for i, h in enumerate(hood)])
        best = 0.0
        for g in np.unique(groups):
            m = groups == g
            away = float(np.linalg.norm(np.median(p64[m], axis=0) - centre))
            score = m.sum() * float(own[m].mean()) ** 2 * float((~tank[m]).mean()) * math.exp(-away / (2.4 * size))
            if m.sum() >= max(12, 0.03 * n) and score > best:
                best, det = score, m
    if not det.any() and n > 8:  # one controller or none: the far end of the venue's longest axis
        axis = np.linalg.eigh(np.cov((p64 - centre).T) + 1e-12 * np.eye(3))[1][:, -1]
        along = (p64 - centre) @ axis
        det = along >= np.percentile(along, 88.0)

    # Homes of the four machine states: crowded spots of the pool, about one pool-scale apart in all three directions.
    cand = np.flatnonzero(tank & ~det)
    cand = cand if len(cand) else np.arange(n)
    crowd = np.asarray(cKDTree(p64[cand]).query_ball_point(p64[cand], 0.35 * size, return_length=True), dtype=np.float64)
    worth = crowd / max(float(crowd.max()), 1.0) - 0.6 * np.linalg.norm(p64[cand] - np.median(p64[cand], axis=0), axis=1) / size
    low, high = np.percentile(p64[cand, 1], [18.0, 82.0])
    homes: list[int] = []
    for i in range(4):  # low and high by turns, so the cells and the paths between them slant every way
        ok = p64[cand, 1] <= low if i % 2 == 0 else p64[cand, 1] >= high
        if homes:
            gap = np.min(np.linalg.norm(p64[cand, None, :] - p64[None, homes, :], axis=2), axis=1)
            ok = ok & (gap >= 0.85 * size) if np.any(ok & (gap >= 0.85 * size)) else gap >= 0.999 * gap.max()
        homes.append(int(cand[np.argmax(np.where(ok, worth, -9.0))]))
    home = p64[homes]
    heart = home.mean(axis=0)
    # The halting state's home: the middle of the detector, or as far toward it as an eddy can reach.
    spot = np.median(p64[det], axis=0) if det.any() else heart
    if float(np.linalg.norm(spot - heart)) > 3.4 * size:
        spot = heart + (spot - heart) * (3.4 * size / float(np.linalg.norm(spot - heart)))
    # The detector's cell of ink is a ball that just holds the fixture, so the wires round it stay with the pool.
    tight = 1.0
    if det.any():
        to_spot = np.sum(np.square(p64[det] - spot), axis=1)
        to_home = np.min(np.sum(np.square(p64[det][:, None, :] - home[None, :, :]), axis=2), axis=1)
        tight = float(np.clip(0.8 * np.percentile(to_home / np.maximum(to_spot, 1e-12), 10.0), 1.0, 8.0))
    home = np.vstack([home, spot])
    det_dist = np.linalg.norm(p64 - (p64[det][np.argmin(np.linalg.norm(p64[det] - spot, axis=1))] if det.any() else spot), axis=1)

    from_heart = np.linalg.norm(p64 - heart, axis=1)
    reach = float(np.max(np.linalg.norm(home[:4] - heart, axis=1))) + 0.6 * size  # how far the everyday eddies stir
    counts = np.asarray(tree.query_ball_point(p64, 6.0 * pitch, return_length=True), dtype=np.float64)
    excess = np.maximum(1.0, counts / (2.5 * max(1.0, float(np.median(counts)))))
    f32 = np.float32
    return {
        "rows": np.ascontiguousarray(pts.T),
        "tree": tree,
        "size": size,
        "pitch": pitch,
        "drop_r": max(0.4 * size, 3.0 * pitch),
        "home": home,
        "home_m2": (-2.0 * home).astype(f32),  # these two give squared distances to the homes
        "home_sq": np.sum(np.square(home), axis=1)[:, None].astype(f32),
        "tight": f32(tight),
        "det": det.astype(f32),
        "det_dist": det_dist.astype(f32),
        "det_reach": float(det_dist[det].max()) if det.any() else 0.0,
        "shell": (from_heart / (_WAVE * size)).astype(f32),
        "outer": (_ss(0.8 * reach, 1.25 * reach, from_heart) * np.where(det, 0.35, 1.0)).astype(f32),
        "gain255": (np.clip(1.0 / excess, 0.15, 1.0) * 255.0).astype(f32),
        "calm": np.clip(1.0 / excess, 0.15, 1.0).astype(f32),
        "gates": {},
    }


def _gate(topo: dict[str, Any], src: int, dst: int, instr: int, move: int) -> dict[str, Any]:
    """The eddy of one instruction on this venue: centre, axis, radius and how far it turns at each depth."""
    key = (src, dst, instr, move)
    hit = topo["gates"].get(key)
    if hit is not None:
        return hit
    a, b = topo["home"][src], topo["home"][dst]
    d = float(np.linalg.norm(b - a))
    s2 = np.linspace(0.0, 1.0, _LUT)
    if d < 1e-6:  # the state stays: the drop sits in the eye, and the head move sets the sense
        centre, radius, axis = a, 0.9 * topo["size"], _fib(5 * instr + 2)
        turn = 2.0 * _GOLDEN * move * np.square(1.0 - s2)
    else:
        # The drop rides half a turn round the midpoint. Of the Fibonacci axes square to its path, take the one (and
        # the sense) that keeps the most LEDs under the drop all the way, so it never crosses empty air unseen.
        far = dst == _HALT
        at, power = (0.62, 1.5) if far else (0.42, 1.0)
        centre, radius, e = 0.5 * (a + b), 0.5 * d / at, (b - a) / d
        best = -1.0
        for j in range(8):
            f = _fib(5 * instr + j)
            k = f - float(f @ e) * e
            if float(np.linalg.norm(k)) < 0.3:
                continue
            k /= float(np.linalg.norm(k))
            for sense in (1.0, -1.0):
                arc = np.array([centre + _rot(a - centre, k, sense * math.pi * u) for u in np.linspace(0.1, 0.9, 9)])
                seen = np.asarray(topo["tree"].query_ball_point(arc, topo["drop_r"], return_length=True), dtype=np.float64)
                # A venue is wider than it is high, so arcs that stay level always win on LEDs alone. Favour the
                # axes that lie flat as well, or every eddy would turn about the vertical and the dye would stand in columns.
                score = (float(seen.min()) + 0.15 * float(seen.mean()) + 1.0) * (1.2 if j == 0 else 1.0) * (1.0 + _FLAT * (1.0 - abs(float(k[1]))))
                if score > best:
                    best, axis, way = score, k, sense
        shape = np.square(1.0 - np.power(s2, power))
        turn = way * math.pi * shape / float(np.square(1.0 - at ** (2.0 * power)))
    # How much the eddy draws the dye out at each depth: the shear of its turn, as a stretch per unit of turn.
    shear = np.abs(2.0 * s2 * np.gradient(turn, s2))
    shear[-1] = 0.0  # the last entry stands for everything outside the ball
    along = np.outer(axis, axis)  # a turn about the axis keeps this part of a vector, and turns the rest
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    arm = a - centre
    # The spokes of light that the turn winds into spiral arms: one passes through the drop where it starts.
    spoke = arm - along @ arm if d >= 1e-6 else np.cross(axis, _fib(5 * instr + 9))
    spoke = spoke / max(float(np.linalg.norm(spoke)), 1e-9)
    hit = topo["gates"][key] = {
        "centre": centre, "c": centre.astype(np.float32)[:, None], "inv_r2": np.float32((_LUT - 1) / max(radius * radius, 1e-12)),
        "axis": axis.astype(np.float32)[:, None], "axis_row": axis.astype(np.float32), "cross": cross.astype(np.float32),
        "spoke": spoke.astype(np.float32), "spoke2": (cross @ spoke).astype(np.float32), "eye": np.float32((0.2 * radius) ** 2),
        "turn": turn, "shear": shear, "reach": (1.0 - s2) ** 0.6, "swing": 0.0 if d < 1e-6 else way * math.pi,
        "arm": (along @ arm, arm - along @ arm, cross @ arm), "moves": d >= 1e-6,
    }  # fmt: skip
    return hit


def _drop_at(topo: dict[str, Any], comp: dict[str, Any], gates: list[dict[str, Any]], ts: float) -> np.ndarray:
    """Where the drop is: at a home, or on its arc inside the last eddy that has begun to turn."""
    for j in range(len(gates) - 1, -1, -1):
        t0, t1, u0, u1 = comp["plain"][j]
        turned = _ease((ts - t0) / (t1 - t0)) * (1.0 - _ease((ts - u0) / (u1 - u0)))
        if turned > 0.0:
            g = gates[j]
            if not g["moves"]:
                return topo["home"][comp["eddies"][j][1]]
            ang = g["swing"] * turned
            return g["centre"] + g["arm"][0] + g["arm"][1] * math.cos(ang) + g["arm"][2] * math.sin(ang)
    return topo["home"][0]


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render Whirlpool Engine onto any mapped point cloud."""
    n = len(xyz)
    as_f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if as_f32 else np.uint8)

    drop = float(np.clip(params.get("drop", DEFAULTS["drop"]), 0.0, 1.5))
    beat = float(np.clip(params.get("beat", DEFAULTS["beat"]), 0.0, 1.5))
    detector = float(np.clip(params.get("detector", DEFAULTS["detector"]), 0.0, 1.5))
    tt = _EXTRAS.show_time(float(t) * max(0.0, float(params.get("speed", 1.0))))

    topo = _LIVE.get("topo")
    ids = getattr(ctx, "controller_ids", None)
    if topo is None or topo["ref"][0] is not xyz or topo["ref"][1] is not ids:  # the engine passes the same objects per scene, so hashing every frame is waste
        pts = np.ascontiguousarray(xyz, dtype=np.float32)
        groups = np.unique(np.asarray(ids), return_inverse=True)[1] if ids is not None and len(ids) == n else None
        key = hashlib.blake2b(pts.tobytes() + (b"" if groups is None else groups.astype(np.int32).tobytes()), digest_size=8).digest()
        if topo is None or topo["key"] != key:
            topo = _build_topology(pts, groups)
            topo["key"] = key
            _LIVE["topo"] = topo
        topo["ref"] = (xyz, ids)

    # ── Which computation is running, and how far each of its eddies has turned ──────────────────────
    kick, swell, treble = params.get("_music", (0.0, 0.0, 0.0))
    echo, tide, _ = params.get("_music_tail", (0.0, 0.0, 0.0))
    slot = math.floor(tt / _SLOT_S)
    ts = tt - slot * _SLOT_S  # float64: months of uptime lose no precision
    comps = _core(slot)
    ci = max(0, sum(c["start"] <= ts for c in comps) - 1)
    comp = comps[ci]
    before = comps[ci - 1] if ci else _core(slot - 1)[-1]
    gates = [_gate(topo, e[0], e[1], e[2], e[3]) for e in comp["eddies"]]
    turned = _turned(comp["times"], ts)
    f32 = np.float32

    # ── The dye: follow every LED back through the eddies, newest first, to where its fluid started.
    # Points are kept as three long rows (x, y, z), which numpy handles several times faster than n short ones ──
    y = topo["rows"]
    drawn = np.ones(n, dtype=f32)  # how far the stirring has drawn out the dye at each LED
    still = None
    # Each eddy shows as two spokes of light from the moment its gate opens. The turn winds them into spiral arms.
    # They leave again at the end of that eddy's un-turn, and newer eddies put older arms in the shade.
    shown = [_ease((ts - t0 + _GATE_S) / _GATE_S) * (1.0 - _ease((ts - u0) / (u1 - u0))) for t0, _, u0, u1 in comp["plain"]]
    arms = np.zeros(n, dtype=f32)  # how far the dye between the arms sinks
    tint = np.zeros(n, dtype=f32)  # how far each LED lies on an arm
    newer = 0.0
    for j in range(len(gates) - 1, -1, -1):
        if shown[j] <= 1e-4:
            continue
        g = gates[j]
        t0, t1, u0, u1 = comp["plain"][j]
        # A finished eddy keeps a slight creep, so the pool never freezes. The drop does not feel it.
        settled = _ease((ts - t1) / 2.0) * _ease((u0 - ts) / 2.0)
        creep = 1.0 + _CREEP * settled * math.sin(2.0 * math.pi * math.fmod(tt / (11.0 * _PHI ** (j % 3)) + 0.38 * j, 1.0))
        v = y - g["c"]
        at = np.einsum("ij,ij->j", v, v)
        at *= g["inv_r2"]
        np.minimum(at, f32(_LUT - 1), out=at)  # outside the ball: the last entry, which turns nothing
        at = at.astype(np.intp)
        ang = (-turned[j] * (creep + (0.020 * swell + 0.012 * tide) * settled)) * g["turn"]
        ca, sa = np.cos(ang).astype(f32)[at], np.sin(ang).astype(f32)[at]
        across = g["cross"] @ v
        y = v * ca + across * sa + g["axis"] * ((g["axis_row"] @ v) * (f32(1.0) - ca)) + g["c"]
        drawn *= (1.0 + turned[j] * g["shear"]).astype(f32)[at]
        v = y - g["c"]
        a, b = np.square(g["spoke"] @ v), np.square(g["spoke2"] @ v)
        crest = f32(0.5) + f32(0.5) * (a - b) / (a + b + g["eye"])  # 1 on the two arms, 0 between them and in the eye
        lift = (shown[j] * _SHADE**newer * g["reach"]).astype(f32)[at]
        crest *= lift
        tint += crest
        arms += f32(_TROUGH) * (crest - lift)
        newer += shown[j]
        # Dye that moves fast past the strands shows blurred, as anything in motion does, and sharpens as it stops.
        fwd, back = (ts - t0) / (t1 - t0), (ts - u0) / (u1 - u0)
        spin = 6.0 * fwd * (1.0 - fwd) / (t1 - t0) if 0.0 < fwd < 1.0 else 6.0 * back * (1.0 - back) / (u1 - u0) if 0.0 < back < 1.0 else 0.0
        if spin > 0.0 and still is None:
            pace = np.sqrt(np.einsum("ij,ij->j", across, across)) * (np.abs(g["turn"]) * (spin / (_BLUR * topo["pitch"]))).astype(f32)[at]
            still = f32(1.0) / (f32(1.0) + np.square(pace))

    # ── Colour: each LED takes the ink its fluid started with. Round every home the ink lies in rings, light and
    # deep by turns, as when a marbler drops ink into ink. Hue only ever rotates along the arc ──
    d2 = topo["home_m2"] @ y
    d2 += np.einsum("ij,ij->j", y, y)
    d2 += topo["home_sq"]
    d2[_HALT] *= topo["tight"]
    nearest = d2.min(axis=0)
    # Where the stirring has drawn the dye finer than the strands can show, it shows as its mean, as diffusion
    # would leave it. The un-stir brings the detail back.
    crisp = f32(1.0) / (f32(1.0) + np.square(drawn * f32(1.0 / _FINE)))
    if still is not None:
        crisp *= still
    w = d2 - nearest
    w *= f32(-1.0 / (0.1 * topo["size"] ** 2)) * (f32(0.12) + f32(0.88) * crisp)
    np.exp(w, out=w)
    w /= w.sum(axis=0)
    mix = _ease((ts - comp["start"]) / (comp["plain"][0][0] - comp["start"]))  # re-inked before the first eddy turns
    # Fresh ink spreads its rings outward from each home, by less than one ring, into this computation's pattern.
    phase = before["phase"] + mix * ((comp["phase"] - before["phase"]) % (2.0 * math.pi))
    # Each ink source carries a pulse out into its own eddy, even where the dye folds.
    radius = np.sqrt(np.maximum(nearest, f32(0.0)))
    lag = np.minimum(radius / f32(topo["size"]), f32(1.0)) * f32(1.45 * (echo - kick))
    ring = np.cos(radius * f32(2.0 * math.pi / (_RING * topo["size"])) - f32(phase + 1.45 * kick) - lag)
    ring *= ((before["cores"] + mix * (comp["cores"] - before["cores"])).astype(f32) @ w) * crisp
    breath = 3.0 * math.sin(2.0 * math.pi * math.fmod(tt / 89.0, 1.0)) + 2.0 * math.sin(2.0 * math.pi * math.fmod(tt / (89.0 * _PHI), 1.0))
    inks = before["hues"] + mix * (comp["hues"] - before["hues"]) + breath
    hue = inks.astype(f32) @ w
    # The deep rings lean a step toward the middle of the arc, so a cell has two tones and no hue leaves the arc.
    mid = f32(inks[:4].mean())
    hue += np.clip((mid - hue) * f32(0.05), f32(-1.0), f32(1.0)) * f32(9.0) * (f32(1.0) - ring)
    # Each home holds one drop of ink in clear dark water. The eddies wind the drops into spiral arms.
    bass, _, _ = params.get("_audio", (0.0, 0.0, 0.0))
    dye = _ss(f32((0.9 + 0.04 * bass) * topo["size"]), f32(0.4 * topo["size"]), np.sqrt(np.maximum(nearest, f32(0.0))))
    if still is not None:  # ink that sweeps fast past the strands shows blurred toward its mean, like the rings
        dye = dye * still + f32(0.45) * (f32(1.0) - still)
    dye *= f32(1.0) - f32(0.7) * w[_HALT]  # the detector holds only a faint ink of its own until a halt fills it
    dye *= f32(0.5 * (1.0 + _DEEP)) + f32(0.5 * (1.0 - _DEEP)) * ring
    dye *= ((before["vals"] + mix * (comp["vals"] - before["vals"])).astype(f32) @ w) * f32(_INK)
    level = dye * (f32(1.0) + arms)

    # ── The force: two beats per step close in on the pool from outside. They run backward in the un-stir ──
    if beat > 0.01:
        rate, back_total = comp["beat"]
        if ts <= comp["fwd_end"]:
            phase = rate * (ts - comp["start"])
        else:
            phase = rate * (comp["fwd_end"] - comp["start"]) - back_total * (ts - comp["fwd_end"]) / (comp["end"] - comp["fwd_end"])
        pulse = np.cos(f32(2.0 * math.pi) * (topo["shell"] + f32(math.fmod(phase, 1.0) + 0.12 * echo + 0.06 * treble)))
        pulse = np.square(np.square(f32(0.5) + f32(0.5) * pulse))
        pulse *= topo["outer"]
        level += f32(0.6 * beat) * pulse  # the beats light the dark outlying wires as they pass
        # A beat also carries the wires it crosses a step along the arc, toward the arc's middle so it never leaves it.
        hue += np.clip((mid - hue) * f32(0.05), f32(-1.0), f32(1.0)) * f32(16.0 * min(beat / 0.6, 1.0)) * pulse
    at = (hue * f32(2.0)).astype(np.intp)
    rgb = _VIVID.take(at, axis=1) * np.clip(level, f32(0.0), f32(1.3))
    # Blue water shows wherever the ink is thin: between the drops and in the troughs between the arms.
    rgb += _VIVID[:, int(_WATER_HUE * 2), None] * (f32(_WATER) * np.clip(f32(1.0) - level * f32(1.0 / 0.4), f32(0.0), f32(1.0)))
    # An arm is the foam on the whirlpool: the same hue, lighter and paler, at full drive.
    foam = _FOAM.take(at, axis=1)
    foam -= rgb
    foam *= np.minimum(tint, f32(1.0)) * topo["calm"]  # less white where LEDs crowd, so a dense core keeps its colour
    rgb += foam

    # ── The detector after a halt: gold fills the fixture from where the drop landed, and drains in the un-stir ──
    t0, t1, u0, u1 = comp["plain"][-1]
    if comp["halted"] and detector > 0.01 and ts > t1:
        full = _ease((ts - t1) / 6.0) * (1.0 - _ease((ts - u0) / (u1 - u0)))
        soft = 0.75 * topo["drop_r"]
        front = full * min(detector / 0.8, 1.0) * (topo["det_reach"] + 2.0 * soft)
        gold = topo["det"] * _ss(front, front - 2.0 * soft, topo["det_dist"])
        # The step from a cool ink to gold passes through a dim value, never through a mix of the two.
        # The gold keeps the rings of the ink it replaces, so the fixture fills with texture, not a flat block.
        rgb = rgb * np.square(f32(1.0) - gold) + _GOLD[:, None] * (np.square(gold) * (f32(0.7) + f32(0.3) * ring))

    # ── The drop: a gold ball with a short wake, carried by the exact motion ─────────────────────────
    if drop > 0.01:
        radius = (0.6 + 0.57 * drop) * topo["drop_r"] * (1.0 + 0.22 * kick)
        trail = [_drop_at(topo, comp, gates, ts - 0.17 * j).astype(f32)[:, None] for j in range(5)]
        speed = float(np.linalg.norm(trail[0] - trail[1])) / 0.17
        soft = max(0.4 * radius, 0.3 * speed)  # a soft edge, wider when fast, so no LED switches in one frame
        # The heart is white while the machine reads a 1: from the gate's opening to the end of that eddy's turn.
        reading = sum(e[4] * _ease((ts - t[0] + _GATE_S) / _GATE_S) * _ease((t[1] - ts) / 1.5) for e, t in zip(comp["eddies"], comp["plain"]))
        gap = topo["rows"] - trail[0]
        moat = 0.6 * radius  # the drop pushes the dye aside: a dim shell round the ball, so it reads as a ball from every side
        near = np.flatnonzero(np.einsum("ij,ij->j", gap, gap) < (radius + soft + moat + 0.68 * speed) ** 2)
        spot, lit = topo["rows"][:, near], rgb[:, near]
        gap = spot - trail[0]
        dist = np.sqrt(np.einsum("ij,ij->j", gap, gap))
        lit = lit * (1.0 - 0.7 * min(drop, 1.0) * _ss(radius + soft + moat, radius + soft, dist))
        for j in range(4, -1, -1):
            if j and float(np.linalg.norm(trail[j] - trail[0])) < 0.05 * radius:
                continue
            gap = spot - trail[j]
            dist = np.sqrt(np.einsum("ij,ij->j", gap, gap))
            on = _ss(radius * (1.0 - 0.15 * j) + soft, radius * (1.0 - 0.15 * j) - soft, dist)
            ink = _WAKE[j][:, None]
            if j == 0:
                white = _ss(0.55 * radius, 0.2 * radius, dist) * (0.1 + 0.8 * reading)
                ink = _GOLD[:, None] * (1.0 - white) + _WHITE_GOLD[:, None] * white
            lit = np.maximum(lit * (1.0 - on), ink * on)
        rgb[:, near] = lit

    # ── Dense-cluster damping and a clean dark floor ─────────────────────────────────────────────────
    out = np.minimum(rgb * topo["gain255"], f32(255.0))
    out *= np.maximum(f32(1.0), f32(8.0) / np.maximum(out.max(axis=0), f32(1e-3)))  # a low glow on every LED, never off
    # Channels never rest inside the dither band: below 3 is off, above it at least 6.
    out = np.where(out < 3.0, f32(0.0), np.maximum(out, f32(6.0)))
    if as_f32:
        return np.ascontiguousarray(out.T, dtype=f32)
    return np.ascontiguousarray(np.clip(np.rint(out), 0.0, 255.0).T, dtype=np.uint8)
