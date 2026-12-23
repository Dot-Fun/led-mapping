"""Binary Star: two suns circle each other at the heart of the venue and drag a spiral of fire through it.

Matter pulled from the pair winds outward in two arms. Colour is temperature: blackbody light, from the blue-white
of the young star through gold and orange to the deep red of cooling gas.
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
Flow, finish, show_time, turn, venue = _light.Flow, _light.finish, _light.show_time, _light.turn, _light.venue

NAME = "Binary Star"
DESCRIPTION = (
    "Two suns, one gold and one blue-white, circle each other inside the venue. Their gravity winds two arms of burning "
    "gas outward through every strand, cooling from white gold through orange to deep ruby."
)
DEFAULTS = {"speed": 1.0, "winding": 0.6, "turbulence": 0.5, "stars": 0.8}

_FLOW = Flow(23, 1.4)
_HEAT = np.stack([
    np.interp(np.linspace(0, 1, 512), [0, 0.3, 0.55, 0.8, 1], c)
    for c in ([0.20, 0.52, 1.0, 1.0, 1.0], [0.0, 0.003, 0.085, 0.36, 0.62], [0.035, 0.05, 0.0, 0.0, 0.14])
], axis=1).astype(np.float32)  # fmt: skip
_BLUE = np.array([0.05, 0.27, 1.0], np.float32)
_GOLD = np.array([1.0, 0.66, 0.16], np.float32)


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    if len(xyz) == 0:
        return finish(np.zeros((0, 3), np.float32), params)
    get = lambda k: float(params.get(k, DEFAULTS[k]))
    tt = show_time(float(t) * get("speed"))
    beat, swell, _ = params.get("_music", (0.0, 0.0, 0.0))
    p = venue(xyz)
    q = _FLOW.carry(p, tt, 0.42 * get("turbulence"), 3)
    # The disc is tilted and its axis slowly swings, so no side of the venue is the front.
    sway = turn(tt, 149.0)
    ax, az = 0.38 * math.cos(sway), 0.38 * math.sin(sway)
    x, z = q[:, 0] - ax * q[:, 1], q[:, 2] - az * q[:, 1]
    r = np.sqrt(x * x + z * z + 0.02)
    spin = turn(tt, 13.0)
    # Two logarithmic arms. Height twists them into a double helix on the hanging strands.
    arm = 2.0 * (np.arctan2(z, x) - spin) + (2.2 + 2.4 * get("winding")) * np.log(r + 0.25) + 1.5 * q[:, 1]
    arm = 0.5 + 0.5 * np.cos(arm - 0.25 * swell)
    heat = arm**1.8 * (0.98 - 0.16 * np.minimum(r, 2.0)) + 0.10 * np.sin(5.0 * r - turn(tt, 5.0))
    heat = np.clip(heat + 0.06 * beat, 0.0, 1.0)
    rgb = _HEAT[(heat * 511.0).astype(np.intp)]
    # The stars themselves: bright bodies on an orbit that breathes and rocks.
    wide = 0.62 + 0.12 * math.sin(turn(tt, 41.0))
    for side, colour, size in ((1.0, _BLUE, 0.36), (-1.0, _GOLD, 0.44)):
        c = np.array([side * wide * math.cos(spin * 1.0), side * 0.22 * math.sin(turn(tt, 26.0)), side * wide * math.sin(spin)], np.float32)
        d2 = np.sum((p - c) ** 2, axis=1) / size**2
        glow = np.minimum(1.0, 1.5 * np.exp(-1.4 * d2)) * min(1.0, get("stars"))
        rgb = rgb * (1.0 - glow)[:, None] + colour * glow[:, None]
    return finish(rgb, params)
