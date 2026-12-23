"""Medusa Choir: giant jellyfish swim through the venue, and the hanging strands become their tentacles.

Each animal is a body that contracts, jets forward and glides. Its bell is a soft dome with a lit rim. Below it,
waves of light run down the tentacles after every stroke. They swim in a deep blue sea that glows where they pass.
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
Flow, finish, show_time, smooth, turn, venue = _light.Flow, _light.finish, _light.show_time, _light.smooth, _light.turn, _light.venue

NAME = "Medusa Choir"
DESCRIPTION = (
    "Giant jellyfish drift through a sapphire sea. Each bell of rose and coral light contracts, glides and sends slow "
    "waves of light down the hanging strands, which become its tentacles."
)
DEFAULTS = {"speed": 1.0, "size": 0.6, "tentacles": 0.8, "sea": 0.6}

_FLOW = Flow(37, 1.6)
_BELLS = (  # hue of the bell, of its tentacles, wander periods, stroke period, place in the circle
    ((1.0, 0.055, 0.20), (1.0, 0.02, 0.36), 34.0, 47.0, 5.3, 0.0),
    ((1.0, 0.22, 0.035), (1.0, 0.05, 0.10), 41.0, 31.0, 6.1, 1 / 3),
    ((1.0, 0.03, 0.72), (0.80, 0.02, 0.95), 45.0, 37.0, 5.7, 2 / 3),
)


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    if len(xyz) == 0:
        return finish(np.zeros((0, 3), np.float32), params)
    get = lambda k: float(params.get(k, DEFAULTS[k]))
    tt = show_time(float(t) * get("speed"))
    beat, swell, _ = params.get("_music", (0.0, 0.0, 0.0))
    p = venue(xyz)
    q = _FLOW.carry(p, tt, 0.22, 3)
    sea = 0.5 + 0.5 * np.sin(q @ np.array([2.1, 1.4, -1.9], np.float32) + turn(tt, 11.0))
    rgb = (np.array([0.0, 0.03, 0.24], np.float32) + np.array([0.0, 0.17, 0.30], np.float32) * (sea**2)[:, None]) * np.float32(0.4 + get("sea"))
    for bell, trail, ox, oz, beat_s, off in _BELLS:
        a = turn(tt, 37.0, off) + 0.45 * math.sin(turn(tt, ox, off))  # they circle together, each at its own pace
        far = 0.62 + 0.14 * math.sin(turn(tt, oz, 2.0 * off))
        c = np.array([far * math.cos(a), 0.12 + 0.10 * math.sin(turn(tt, 0.4 * ox, off)), far * math.sin(a)], np.float32)
        stroke = 0.5 - 0.5 * math.cos(turn(tt, beat_s, off))
        wide = (0.46 + 0.32 * get("size")) * (1.0 - 0.17 * stroke + 0.05 * swell)
        tall = 0.46 * (1.0 + 0.22 * stroke)
        d = q - c
        flat = np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2)
        up = d[:, 1]
        dome = np.sqrt((flat / wide) ** 2 + (np.maximum(up, 0.0) / tall) ** 2 + (np.minimum(up, 0.0) / 0.10) ** 2)
        body = smooth(1.15, 0.75, dome)
        # Tentacles: under the bell, drawn in after a stroke, with light running down them.
        below = np.maximum(-up, 0.0)
        reach = smooth(1.0, 0.55, flat / (wide * (1.0 + 0.25 * np.sin(4.0 * below - turn(tt, beat_s, off))))) * np.exp(-0.6 * below)
        run = 0.12 + 0.88 * (0.5 + 0.5 * np.cos(7.5 * below - turn(tt, beat_s, off) * 1.0)) ** 2
        legs = np.float32(1.2 * get("tentacles")) * reach * run * (up < 0.05)
        cover = np.clip(np.maximum(body, legs), 0.0, 1.0)[:, None]
        core = (0.55 + 0.45 * stroke + 0.1 * beat) * smooth(0.75, 0.1, dome)
        warm = np.where((body > legs)[:, None], np.asarray(bell, np.float32), np.asarray(trail, np.float32))
        warm = warm + (np.array([1.0, 0.50, 0.32], np.float32) - warm) * (0.75 * core)[:, None]
        rgb = rgb * (1.0 - cover) + warm * cover
    return finish(rgb, params)
