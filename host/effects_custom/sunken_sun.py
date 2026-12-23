"""Sunken Sun: the venue lies on the floor of a clear lagoon and the sun shines down through the waves.

Real caustics. The sea surface is a sum of water waves that obey deep-water dispersion. Each LED finds the ray
that reaches it, and its brightness is the inverse of how much the surface spreads that ray's bundle. Red, green
and blue bend by different amounts, so every bright shaft has a prismatic edge. The colour runs one way only, from
deep water through emerald to gold, because gold laid over cyan turns to mud.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _load_shared() -> Any:
    """The engine loads modes by file path, so a plain import of a neighbour file would fail."""
    name = "ledmap_living_light"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("_living_light.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
    return sys.modules[name]


_light = _load_shared()
finish, show_time, turn, venue = _light.finish, _light.show_time, _light.turn, _light.venue

NAME = "Sunken Sun"
DESCRIPTION = (
    "The venue rests on the floor of a lagoon. Sunlight bends through real waves overhead and falls as a drifting net "
    "of gold shafts with prismatic edges, sweeping through emerald and turquoise water."
)
DEFAULTS = {"speed": 1.0, "swell": 0.6, "focus": 0.6, "prism": 0.6}

_N = 9
_rng = np.random.default_rng(5)
_ANGLE = np.arange(_N) * 2.399963  # golden angle: waves from every side, no preferred direction
_LEN = np.geomspace(0.8, 2.3, _N)[_rng.permutation(_N)]
_K = (2 * math.pi / _LEN * np.stack([np.cos(_ANGLE), np.sin(_ANGLE)])).astype(np.float32)
_PERIOD = 11.5 * np.sqrt(_LEN)  # deep-water dispersion: long waves run faster
_AMP = (_LEN**1.5 / np.sqrt(np.sum(_LEN**3))).astype(np.float32)
_XX, _ZZ, _XZ = _K[0] ** 2 * _AMP, _K[1] ** 2 * _AMP, _K[0] * _K[1] * _AMP
_WATER = np.stack([
    np.interp(np.linspace(0, 1, 512), [0, 0.30, 0.52, 0.70, 0.84, 1], c)
    for c in ([0, 0, 0, 0.30, 1.0, 1.0], [0.045, 0.26, 0.56, 0.66, 0.60, 0.74], [0.26, 0.40, 0.17, 0.02, 0.03, 0.20])
], axis=1).astype(np.float32)  # fmt: skip


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    if len(xyz) == 0:
        return finish(np.zeros((0, 3), np.float32), params)
    get = lambda k: float(params.get(k, DEFAULTS[k]))
    tt = show_time(float(t) * get("speed"))
    beat, swell, _ = params.get("_music", (0.0, 0.0, 0.0))
    p = venue(xyz)
    phase = np.array([turn(tt, s, 0.37 * i) for i, s in enumerate(_PERIOD)], np.float32)
    lean = turn(tt, 211.0)  # the sun crosses the sky, so the shafts lean and swing
    depth = 1.3 - p[:, 1]
    at = p[:, [0, 2]] + depth[:, None] * np.array([0.45 * math.cos(lean), 0.45 * math.sin(lean)], np.float32)
    bend = 0.042 * (0.5 + get("swell")) * (1.0 + 0.12 * swell)
    # Walk the ray back to the surface point it came through.
    src = at
    for _ in range(3):
        src = at + (np.cos(src @ _K + phase) * _AMP) @ _K.T * (bend * 0.55 * depth)[:, None]
    wave = np.sin(src @ _K + phase)
    xx, zz, xz = wave @ _XX, wave @ _ZZ, wave @ _XZ
    light = []
    for tint in (-1.0, 0.0, 1.0):
        d = bend * (1.0 + 0.16 * get("prism") * tint) * depth
        spread = (1.0 - d * xx) * (1.0 - d * zz) - (d * xz) ** 2
        light.append(1.0 / np.sqrt(spread**2 + 0.03))
    light = np.stack(light, axis=1)
    gain = np.float32(0.9 + 0.9 * get("focus") + 0.15 * beat)
    sun = 0.27 + 0.30 * gain * np.log(light)
    # The long swell carries the water from sapphire to emerald. Each colour channel reads its own ray.
    tide = 0.07 * np.sin(1.1 * p[:, 0] - 1.4 * p[:, 2] + 0.8 * p[:, 1] + turn(tt, 29.0))
    at = (np.clip(sun + tide[:, None], 0.0, 1.0) * 511.0).astype(np.intp)
    return finish(np.stack([_WATER[at[:, c], c] for c in range(3)], axis=1), params)
