"""Opal Tide: the venue hangs inside one vast soap film.

The colour is not a palette. White light is reflected from both faces of a film a few hundred nanometres
thick, the two reflections interfere at each wavelength, and the eye's response turns the spectrum into
linear RGB. A slow flow stirs the film, so its thickness folds into long marbled currents.
"""
from __future__ import annotations

import importlib.util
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

NAME = "Opal Tide"
DESCRIPTION = (
    "The whole venue hangs inside a living soap film. Real thin-film interference turns its thickness into rose, "
    "gold, jade and peacock light, and a slow tide folds the colours through each other like marbled silk."
)
DEFAULTS = {"speed": 1.0, "swirl": 0.6, "richness": 0.7, "sheen": 0.6}

_FLOW = Flow(11, 2.8)
_NM = (200.0, 620.0)


def _film_colours() -> np.ndarray:
    """Linear RGB of a soap film for 1,024 thicknesses across _NM."""
    lam = np.linspace(390.0, 710.0, 161)

    def lobe(mu: float, lo: float, hi: float) -> np.ndarray:
        return np.exp(-0.5 * ((lam - mu) / np.where(lam < mu, lo, hi)) ** 2)

    # CIE 1931 colour matching, the Gaussian fit of Wyman, Sloan and Shirley (2013).
    xyz = np.stack([
        1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7) - 0.065 * lobe(501.1, 20.4, 26.2),
        0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1),
        1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8),
    ])  # fmt: skip
    to_rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    nm = np.linspace(*_NM, 1024)
    seen = np.sin(2.0 * np.pi * 1.33 * nm[:, None] / lam) ** 2  # both faces, half a wave lost at the first
    rgb = seen @ (to_rgb @ xyz).T
    rgb /= (to_rgb @ xyz).sum(axis=1)
    rgb = np.maximum(rgb - 0.86 * rgb.min(axis=1, keepdims=True), 0.0)  # LEDs have no dark room round them: drop the grey
    rgb /= rgb.max(axis=1, keepdims=True)
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
    rgb = rgb * np.minimum(1.0, (0.42 / luma) ** 0.6)[:, None]
    # The order of the colours is physics. How long the film dwells on each is taste: it hurries through acid lime.
    lime = np.clip(np.minimum(rgb[:, 0], rgb[:, 1]) - rgb[:, 2], 0.0, 1.0) * (rgb[:, 1] > 0.7 * rgb[:, 0])
    dwell = np.cumsum(1.0 - 0.75 * np.minimum(1.0, 2.0 * lime))
    even = np.linspace(dwell[0], dwell[-1], 1024)
    return np.stack([np.interp(even, dwell, rgb[:, c]) for c in range(3)], axis=1).astype(np.float32)


_FILM = _film_colours()


def render(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    if len(xyz) == 0:
        return finish(np.zeros((0, 3), np.float32), params)
    get = lambda k: float(params.get(k, DEFAULTS[k]))
    tt = show_time(float(t) * get("speed"))
    beat, swell, _ = params.get("_music", (0.0, 0.0, 0.0))
    p = venue(xyz)
    q = _FLOW.carry(p, tt, 0.95 * get("swirl") * (1.0 + 0.10 * swell))
    # Thickness: broad waves in the stirred film, crossing in directions that never line up.
    fold = (
        np.sin(q @ np.array([1.5, 0.9, 0.6], np.float32) + turn(tt, 21.0))
        + np.sin(q @ np.array([-0.8, 1.1, 1.4], np.float32) - turn(tt, 29.0))
        + 0.7 * np.sin(q @ np.array([1.2, -0.9, -1.7], np.float32) + turn(tt, 17.0))
    ) / 2.7
    middle = 0.52 + 0.14 * np.sin(turn(tt, 97.0))
    u = np.clip(middle + (0.50 * get("richness")) * fold + 0.03 * beat, 0.0, 1.0)
    rgb = _FILM[(u * 1023.0).astype(np.intp)]
    # Sheen: a soft light slides over the film and lifts or rests whole regions of it.
    glint = 0.5 + 0.5 * np.sin(q @ np.array([-2.2, 1.2, 1.7], np.float32) + turn(tt, 9.0))
    level = 1.0 - get("sheen") * 0.92 * (1.0 - glint) ** 1.3
    return finish(rgb * level[:, None], params)
